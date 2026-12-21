"""CPU-only E52 controls using E49 and E51 candidates from E48-E."""
import argparse
import multiprocessing as mp
import os
from pathlib import Path
from types import SimpleNamespace

from labeldistill.evaluation import e49, e51, e52, tta_pipeline as p
from labeldistill.evaluation.tta_core import VIEW_SPECS, merge_candidates

MODES = ("P3", "P4", *e52.GEOMETRY)


def ablations():
    drops = {"no_bev": e52.FLIPS, "no_image": ("image_flip",)}
    for flip in e52.FLIPS:
        suffix = flip.split("_")[-1]
        drops["drop_" + suffix] = (flip,)
        drops["keep_" + suffix] = tuple(x for x in e52.FLIPS if x != flip)
    return {name: tuple(v for v in e52.OLD_GROUPS["replace9"] if v not in excluded)
            for name, excluded in drops.items()}


def merge(folder, views, cache, pair, tokens, config, world):
    from labeldistill.evaluation import tta_combinations as c
    hc = c.build_j4_model_configs(config).head
    head = SimpleNamespace(test_cfg=hc["test_cfg"], num_classes=[
        t["num_class"] for t in hc["tasks"]])
    VIEW_SPECS.update(e52.OLD)
    for rank in range(world):
        local = tokens[rank::world]
        records = e51.load_rank(cache, rank, local)
        records.update(e52.load_pair(pair, rank, local))
        merged = []
        for i in range(len(local)):
            meta = records["identity"][i]["meta"]
            pred = merge_candidates(head, {v: records[v][i]["tasks"] for v in views}, meta)
            c.check_prediction(pred)
            merged.append({"meta": meta, "prediction": pred})
        c.atomic_save(folder / f"rank_{rank:03d}.pt", merged)
        print(f"merged {rank + 1}/{world}", flush=True)
    return c.evaluate_group(folder, world, tokens, config, False)["results_sha256"]


def run(args):
    from labeldistill.evaluation import tta_combinations as c, tta_class_policy as policy
    name, out, smoke, commit = args
    folder = out / name
    folder.mkdir()
    with (folder / "log").open("w") as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
        world = 2 if smoke else 16
        cache, _ = e51.source("E", smoke, world)
        tokens = c.read_json(cache / "views.json")["tokens"]
        cache, digest, base_hash = e51.inputs("E", smoke, world, tokens)
        pair, body_hash = e52.prior(smoke, tokens, base_hash)
        config = c.load_and_resolve_config(str(cache / "config/resolved_config.yaml"), [],
                                           project_root=str(p.ROOT)).config
        e52.validate("E", config, e49.CHECKPOINT)
        state = dict(status="preparing", name=name, started=p.now(), commit=commit,
                     cache=str(cache), cache_metadata_sha256=digest, pair=str(pair),
                     pair_metadata_sha256=e52.SMOKE_DIGEST if smoke else e52.PAIR_DIGEST,
                     checkpoint_sha256=e49.CHECKPOINT_SHA256, b0_sha256=base_hash,
                     source_config_sha256=e49.SOURCE_CONFIG_SHA256, full_val=not smoke)
        manifest = folder / "pipeline.json"
        p.save_json(manifest, state)
        try:
            if name in MODES:
                views = e52.OLD_GROUPS["replace9"]
                path = pair / "groups/replace9/results_nusc.json"
                mode = name
            else:
                views = ablations()[name]
                mode = "P3"
                state["status"] = "merging"
                p.save_json(manifest, state)
                body_hash = merge(folder / "body", views, cache, pair, tokens, config, world)
                path = folder / "body/results_nusc.json"
            state.update(status="evaluating", body=str(path), views=views)
            p.save_json(manifest, state)
            base = policy.checked_json(cache / "groups/B0/results_nusc.json", base_hash)
            result = e52.score(folder / "score", path, body_hash, base, tokens, config,
                               not smoke, views, mode)
            state.update(status="complete", result=result, finished=p.now())
        except BaseException as exc:
            state.update(status="failed", error=repr(exc), finished=p.now())
            raise
        finally:
            p.save_json(manifest, state)
        return state


def main():
    from labeldistill.evaluation import tta_combinations as c
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--smoke", action="store_true")
    args.add_argument("--output-dir", required=True, type=Path)
    opt = args.parse_args()
    commit = c.git("rev-parse", "HEAD")
    if not opt.smoke and (c.git("diff", "HEAD") or
                          c.git("rev-parse", "exp/e52-e-20261221^{commit}") != commit):
        raise ValueError("expected the clean E52 release")
    bundle = c.load_and_resolve_config(str(e49.SOURCE_CONFIG), [], project_root=str(p.ROOT))
    e52.validate("E", bundle.config, e49.CHECKPOINT)
    data = bundle.config.data
    if (p.sha256(p.ROOT / data.root / data.val_info) != c.VAL_INFO_SHA256
            or p.sha256(e49.SOURCE_CONFIG) != e49.SOURCE_CONFIG_SHA256):
        raise ValueError("E48-E source data mismatch")
    out = p.unique_output(opt.output_dir)
    jobs = [(name, out, opt.smoke, commit) for name in (*MODES, *ablations())]
    state = dict(commit=commit, status="running", started=p.now(), groups={},
                 full_val=not opt.smoke, val_sha256=c.VAL_INFO_SHA256)
    file = out / "summary.json"
    p.save_json(file, state)
    try:
        with mp.get_context("fork").Pool(8, maxtasksperchild=1) as pool:
            for row in pool.imap_unordered(run, jobs, chunksize=1):
                state["groups"][row["name"]] = row["result"]
                p.save_json(file, state)
                print(row["name"], row["result"].get("NDS"), flush=True)
        groups = state["groups"]
        if not opt.smoke:
            for name in ("yaw", "vel", "cv_half", "cv_full"):
                if groups[name]["mAP"] != groups["P3"]["mAP"]:
                    raise ValueError(f"AP changed in a fixed-location control: {name}")
            state["ranking_by_nds"] = sorted(
                groups, key=lambda k: (-groups[k]["NDS"], -groups[k]["mAP"],
                                       len(groups[k]["constituent_views"])))
        state.update(status="complete", finished=p.now())
    except BaseException as exc:
        state.update(status="failed", error=repr(exc), finished=p.now())
        raise
    finally:
        p.save_json(file, state)


if __name__ == "__main__":
    main()
