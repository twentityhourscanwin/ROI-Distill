"""E53: fixed E48-E six-view replay, class subsets and motion/orientation controls."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from labeldistill.evaluation import e49, e51, e52, e52_cache, tta_pipeline as p
from labeldistill.evaluation.tta_class_policy import checked_json


TAG = "exp/e53-six-20261222"
SIX = e52_cache.ablations()["no_bev"]
SUBSETS = dict(rot=SIX[:3], img=(SIX[0], *SIX[3:]), noflip=SIX[:3]+SIX[4:], noscale=SIX[:4])
ROUTES = dict(six=(), cv=("construction_vehicle",), bike=("bicycle", "motorcycle"),
              large=("bus", "truck"))
B0 = e52.base_classes("P3")
CONTROL = "six_all_v0_y0"
E52_MANIFEST = "58bd84f700312e02f9415d4b7a8f7fec0b64b637f56785729343d0a61b72400c"
SMOKE_MANIFEST = "70316dd6e133f0f7c2386a75dbcca471a186e73ac9633dec402e108ad22ca517"


@dataclass(frozen=True)
class Recipe:
    family: str
    subset: str
    velocity: int
    yaw: int

    @property
    def reference(self):
        return f"{self.family}_{self.subset}_v0_y0"


def grid():
    jobs = {}
    for family in ROUTES:
        weights = (0, 25, 50, 100) if family == "six" else (0, 50)
        for subset in (("all",) if family == "six" else SUBSETS):
            for v in weights:
                for y in weights:
                    jobs[f"{family}_{subset}_v{v}_y{y}"] = Recipe(family, subset, v, y)
    return jobs


def blend(a, b, recipe):
    out = a.copy()
    if recipe.velocity:
        w = recipe.velocity / 100
        out["velocity"] = [(1-w)*x + w*y for x, y in zip(a["velocity"], b["velocity"])]
    if recipe.yaw:
        w = recipe.yaw / 100
        x, y = np.asarray(a["rotation"]), np.asarray(b["rotation"])
        q = (1-w)*x + (w if x @ y >= 0 else -w)*y
        out["rotation"] = (q / np.linalg.norm(q)).tolist()
    return out


def select(six, base, donor, recipe):
    """Preserve within-class order for nuScenes ties. Never refine B0-routed boxes."""
    names = ROUTES[recipe.family]
    out = [a for a in six if a["detection_name"] not in B0 + names]
    out.extend(a for a in donor if a["detection_name"] in names)
    hits = 0
    if recipe.velocity or recipe.yaw:
        left, right = defaultdict(list), defaultdict(list)
        for i, a in enumerate(out):
            left[a["detection_name"]].append(i)
        for b in base:
            right[b["detection_name"]].append(b)
        for name, ids in left.items():
            others = right[name]
            if not others:
                continue
            d = cdist([out[i]["translation"][:2] for i in ids],
                      [b["translation"][:2] for b in others])
            back = d.argmin(axis=0)
            for row, col in enumerate(d.argmin(axis=1)):
                if back[col] == row and d[row, col] <= 1.0:
                    i = ids[row]
                    out[i] = blend(out[i], others[col], recipe)
                    hits += 1
    out.extend(b for b in base if b["detection_name"] in B0)
    return out, hits


def check_rows(rows, token, limit):
    if len(rows) > limit or any(b["sample_token"] != token for b in rows):
        raise ValueError(f"invalid predictions for {token}")


def inputs(smoke):
    from labeldistill.evaluation import tta_combinations as c
    world = 2 if smoke else 16
    cache, _ = e51.source("E", smoke, world)
    tokens = c.read_json(cache / "views.json")["tokens"]
    cache, digest, b0 = e51.inputs("E", smoke, world, tokens)
    pair, _ = e52.prior(smoke, tokens, b0)
    prior = (p.OUTPUT_ROOT.parents[1] / "maintenance/e52-20261221/cache_smoke"
             if smoke else p.OUTPUT_ROOT / "e52_cache_20261221")
    info = checked_json(prior / "no_bev/pipeline.json", SMOKE_MANIFEST if smoke else E52_MANIFEST)
    config = c.load_and_resolve_config(str(cache / "config/resolved_config.yaml"), [],
                                       project_root=str(p.ROOT)).config
    e52.validate("E", config, e49.CHECKPOINT)
    if (info["status"] != "complete" or info["full_val"] == smoke
            or info["views"] != list(SIX) or info["cache_metadata_sha256"] != digest
            or info["b0_sha256"] != b0 or info["checkpoint_sha256"] != e49.CHECKPOINT_SHA256
            or info["source_config_sha256"] != e49.SOURCE_CONFIG_SHA256
            or p.sha256(e49.SOURCE_CONFIG) != e49.SOURCE_CONFIG_SHA256
            or p.sha256(p.ROOT / config.data.root / config.data.val_info) != c.VAL_INFO_SHA256):
        raise ValueError("E52 input mismatch")
    return tokens, config, info, cache, pair, world


def score(folder, recipe, donor_hash):
    from labeldistill.evaluation import tta_combinations as c
    tokens, config, info, cache, _, _ = CONTEXT
    base = checked_json(cache / "groups/B0/results_nusc.json", info["b0_sha256"])
    body = checked_json(Path(info["body"]), info["result"]["body_sha256"])
    donor = None
    if recipe.subset != "all":
        donor = checked_json(folder.parent / recipe.subset / "results_nusc.json", donor_hash)
    for data in (base, body, donor):
        if data is not None and (data["meta"] != base["meta"] or data["results"].keys() != set(tokens)):
            raise ValueError("wrong tokens or modality")
    evaluator = c.DetNuscEvaluator(class_names=list(config.classes.names),
                                    data_root=str(p.ROOT / config.data.root), output_dir=str(folder))
    hits = total = 0
    for token in tokens:
        rows, n = select(body["results"][token], base["results"][token],
                         donor["results"][token] if donor else (), recipe)
        check_rows(rows, token, evaluator.eval_detection_configs.max_boxes_per_sample)
        body["results"][token] = rows
        hits += n
        total += len(rows)
    if not total or (info["full_val"] and not hits and (recipe.velocity or recipe.yaw)):
        raise ValueError("empty output or no matched pairs")
    dest = folder / "results_nusc.json"
    with dest.open("x") as stream:
        json.dump(body, stream, allow_nan=False, separators=(",", ":"))
    del data, body, base, donor
    result = dict(recipe=asdict(recipe), samples=len(tokens), boxes=total, matches=hits,
                  results_sha256=p.sha256(dest), donor_sha256=donor_hash)
    if folder.name == CONTROL and result["results_sha256"] != info["result"]["results_sha256"]:
        raise ValueError("failed to reproduce E52 no_bev predictions")
    if info["full_val"]:
        evaluator._evaluate_single(str(dest))
        result.update(c.official_metrics(folder, config))
        if folder.name == CONTROL and any(result[k] != info["result"][k]
                                          for k in ("NDS", "mAP", "tp_errors", "class_AP")):
            raise ValueError("E52 metrics changed")
    return result

def run(args):
    out, name, donor_hash = args
    folder = out / name
    with (out / (name + ".log")).open("x") as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
        if name in SUBSETS:
            tokens, config, _, cache, pair, world = CONTEXT
            digest = e52_cache.merge(folder, SUBSETS[name], cache, pair, tokens, config, world)
            return name, digest
        folder.mkdir()
        result = score(folder, grid()[name], donor_hash)
        p.save_json(folder / "val_audit.json", result)
        return name, result


def validate_scores(results):
    if set(results) != set(grid()):
        raise ValueError("incomplete E53 grid")
    for name, recipe in grid().items():
        ref = results[recipe.reference]
        r = results[name]
        if (r["class_AP"] != ref["class_AP"] or r["mAP"] != ref["mAP"]
                or r["boxes"] != ref["boxes"]):
            raise ValueError(f"class AP or count changed: {name}")
        for k, v in r["tp_errors"].items():
            if k == "vel_err" and recipe.velocity or k == "orient_err" and recipe.yaw:
                continue
            if v != ref["tp_errors"][k]:
                raise ValueError(f"protected error changed: {k} in {name}")
    return sorted(results, key=lambda k: (-results[k]["NDS"], -results[k]["mAP"], k))


def main():
    global CONTEXT
    from labeldistill.evaluation import tta_combinations as c
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, required=True, choices=range(1, 17))
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    commit = c.git("rev-parse", "HEAD")
    if not args.smoke and (c.git("diff", "HEAD") or c.git("rev-parse", TAG+"^{commit}") != commit):
        raise ValueError("expected clean E53 tag")
    CONTEXT = inputs(args.smoke)
    info = CONTEXT[2]
    out = p.unique_output(args.output_dir)
    state = dict(status="running", commit=commit, started=p.now(), full_val=not args.smoke,
                 workers=args.workers, checkpoint=str(e49.CHECKPOINT), e52=info,
                 val_sha256=c.VAL_INFO_SHA256, subsets=SUBSETS, routes=ROUTES,
                 donors={}, groups={})
    path = out / "summary.json"
    p.save_json(path, state)
    try:
        jobs = grid()
        for initial in (True, False):
            work = [(out, k, None) for k in SUBSETS] if initial else []
            work.extend((out, k, state["donors"].get(r.subset))
                        for k, r in jobs.items() if (r.family == "six") == initial)
            with mp.get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
                for name, result in pool.imap_unordered(run, work, chunksize=1):
                    target = "donors" if name in SUBSETS else "groups"
                    state[target][name] = result
                    p.save_json(path, state)
                    print(p.now(), name, len(state["groups"]), flush=True)
        if not args.smoke:
            state["ranking_by_nds"] = validate_scores(state["groups"])
        state["status"] = "complete"
    except BaseException as exc:
        state.update(status="failed", error=repr(exc))
        raise
    finally:
        state["finished"] = p.now()
        p.save_json(path, state)


if __name__ == "__main__":
    main()
