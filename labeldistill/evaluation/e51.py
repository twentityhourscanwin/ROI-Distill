"""E51: vary a BEV rotation pair, keeping the other same-model views fixed."""
from dataclasses import asdict
from pathlib import Path

from labeldistill.evaluation import e49, tta_pipeline as p
from labeldistill.evaluation.tta_core import View, VIEW_SPECS

ANGLES = (6.25, 18.75)
E_DIGEST = "73e9fb77dffad6d846731bf76381b2ea00b687e551920a08e1b6fb08ad71a46b"
E_SMOKE_DIGEST = "017772d4b883893310937f4c7acda1291d468b0158887be37ce33f0f64edf27e"


def recipes(angle):
    if angle not in ANGLES:
        raise ValueError("unsupported E51 angle")
    extra = {}
    for sign, value in (("m", -angle), ("p", angle)):
        name = f"bev_rot_{sign}{str(angle).replace('.', 'p')}"
        extra[name] = View(name, bev_rotation=value)
    groups = {}
    for n in (9, 11):
        old = e49.groups()[f"A{n}"]
        groups[f"replace{n}"] = old[:4] + tuple(extra) + old[6:]
        groups[f"add{n + 2}"] = old + tuple(extra)
    return extra, groups


def source(model, smoke, world):
    if model not in ("A", "E") or world != (2 if smoke else 16):
        raise ValueError("invalid model or cache shard count")
    from labeldistill.evaluation import tta_combinations as c
    if model == "A":
        return (c.SMOKE_CACHE, c.SMOKE_DIGEST) if smoke else (c.FULL_CACHE, c.FULL_DIGEST)
    if smoke:
        return p.OUTPUT_ROOT.parent / "diagnostics/e49_four_20261219/run", E_SMOKE_DIGEST
    return p.OUTPUT_ROOT / "e49_e30_four_20261219", E_DIGEST


def validate(model, config, checkpoint):
    spec = e49 if model == "E" else p
    first = {"A": -2, "E": -1}[model]
    if (Path(checkpoint) != spec.CHECKPOINT
            or list(config.data.key_idxes) != [first, -4, -6, -8]
            or config.data.train_history_fallback != "previous_valid"):
        raise ValueError("E51 checkpoint/history mismatch")


def inputs(model, smoke, world, tokens):
    from labeldistill.evaluation import tta_combinations as c
    cache, digest = source(model, smoke, world)
    c.verify_metadata(cache, world, digest)
    m = c.read_json(cache / "pipeline.json")
    v = c.read_json(cache / "views.json")
    spec = e49 if model == "E" else p
    if (m["status"] != "complete" or m["smoke"] != smoke or m["gpus"] != world
            or m["stages"]["inference_and_merge"]["exitcode"] != 0
            or m["checkpoint_sha256"] != spec.CHECKPOINT_SHA256
            or m["source_config_sha256"] != spec.SOURCE_CONFIG_SHA256
            or v["history_fallback"] != "previous_valid"
            or v["views"] != {k: asdict(VIEW_SPECS[k]) for k in e49.groups()["A11"]}
            or v["tokens"] != tokens or len(set(tokens)) != (8 if smoke else 6019)):
        raise ValueError("wrong cache or token sequence")
    return cache, digest, m["summary"]["groups"]["B0"]["results_sha256"]


def load_rank(cache, rank, local):
    from labeldistill.evaluation import tta_combinations as c
    timing = c.read_json(cache / f"rank_{rank:03d}.json")
    return {v: c.load_candidates(cache / "candidates" / v / f"rank_{rank:03d}.pt",
                                 timing["views"][v]["sha256"], local)
            for v in e49.groups()["A11"]}


def check_outputs(predictions):
    if not predictions or not any(len(x) for x in predictions):
        raise ValueError("empty predictions")


def finish(summary, out, tokens, config, cache, digest, base_hash):
    from labeldistill.evaluation.tta_class_policy import (
        B0_CLASSES, checked_json, evaluate_mixed)
    base = checked_json(cache / "groups/B0/results_nusc.json", base_hash)
    results = {}
    for name, audit in summary["groups"].items():
        directory = out / "groups" / (name + e49.SUFFIX)
        path = out / "groups" / name / "results_nusc.json"
        result = evaluate_mixed(directory, path, audit["results_sha256"], base,
                                tokens, config, summary["full_val"])
        result.update(constituent_views=audit["constituent_views"], b0_classes=B0_CLASSES)
        p.save_json(directory / "val_audit.json", result)
        results[directory.name] = result
    summary.update(cache=str(cache), cache_metadata_sha256=digest, b0_sha256=base_hash,
                   intermediates=summary["groups"], groups=results)
    if summary["full_val"]:
        summary["ranking_by_nds"] = sorted(
            results, key=lambda k: (-results[k]["NDS"], -results[k]["mAP"],
                                    len(results[k]["constituent_views"])))


if __name__ == "__main__":
    p.main(e51=True)
