"""E52: E48-E only, fixed val checkpoint, same-model routing and box refinement."""
from collections import defaultdict
import json

import numpy as np
from scipy.spatial.distance import cdist

from labeldistill.evaluation import e49, e51, tta_pipeline as p
from labeldistill.evaluation.tta_core import GROUPS, View

ANGLES = (3.125, 4.6875, 7.8125, 9.375)
OLD, OLD_GROUPS = e51.recipes(6.25)
FLIPS = GROUPS["F4"][1:]
PAIR_DIGEST = "c0b95b59736653d93f1c2760163f43151c09cbea10caad5a0d2d18f318abf390"
SMOKE_DIGEST = "f6002249a3eb2202c739305463cbccaa844d969fcffb8040f97848b6c3693eb3"
POLICIES = {"nine": ("P2", "P3"), "six": ("P3",), "eleven": ("P3",)}
GEOMETRY = ("cv_full", "cv_half", "xy", "vel", "yaw", "joint")


def recipes(angle):
    if angle not in ANGLES:
        raise ValueError("unsupported E52 rotation")
    pair = {}
    for sign, value in (("m", -angle), ("p", angle)):
        name = f"bev_rot_{sign}{str(angle).replace('.', 'p')}"
        pair[name] = View(name, bev_rotation=value)
    old = OLD_GROUPS["replace9"]
    nine = old[:4] + tuple(pair) + old[6:]
    return pair, dict(nine=nine, six=tuple(k for k in nine if k not in FLIPS),
                      eleven=nine + tuple(OLD))


def validate(model, config, checkpoint):
    if model != "E":
        raise ValueError("E52 only supports E48-E")
    e51.validate(model, config, checkpoint)
    e49.validate(config)


def prior(smoke, tokens, base_hash):
    from labeldistill.evaluation import tta_combinations as c
    if smoke:
        path = p.OUTPUT_ROOT.parents[1] / "maintenance/e51-20261220/smoke"
    else:
        path = p.OUTPUT_ROOT / "e51_E_6p25_20261220"
    c.verify_metadata(path, 2 if smoke else 16, SMOKE_DIGEST if smoke else PAIR_DIGEST)
    manifest = c.read_json(path / "pipeline.json")
    summary = manifest["summary"]
    if (manifest["status"] != "complete" or manifest["smoke"] != smoke
            or manifest["checkpoint_sha256"] != e49.CHECKPOINT_SHA256
            or manifest["source_config_sha256"] != e49.SOURCE_CONFIG_SHA256
            or summary["model"] != "E" or summary["angle"] != 6.25
            or summary["b0_sha256"] != base_hash or summary["new_views"] != list(OLD)
            or c.read_json(path / "views.json")["tokens"] != tokens):
        raise ValueError("wrong E51 cache")
    return path, summary["intermediates"]["replace9"]["results_sha256"]


def load_pair(path, rank, local):
    from labeldistill.evaluation import tta_combinations as c
    info = c.read_json(path / f"rank_{rank:03d}.json")
    return {v: c.load_candidates(path / "candidates" / v / f"rank_{rank:03d}.pt",
                                 info["views"][v]["sha256"], local) for v in OLD}


def base_classes(mode):
    if mode not in ("P2", "P3", "P4", *GEOMETRY):
        raise ValueError("unknown routing policy")
    names = ("pedestrian", "traffic_cone")
    if mode != "P2":
        names += ("trailer",)
    if mode == "P4":
        names += ("construction_vehicle",)
    return names


def refine(a, b, mode):
    result = a.copy()
    if mode in ("xy", "joint"):
        result["translation"] = [(x + y) / 2 for x, y in zip(
            a["translation"][:2], b["translation"][:2])] + [a["translation"][2]]
    if mode in ("vel", "joint"):
        result["velocity"] = [(x + y) / 2 for x, y in zip(a["velocity"], b["velocity"])]
    if mode == "cv_full":
        result["rotation"] = b["rotation"]
    if mode in ("yaw", "joint", "cv_half"):
        x, y = np.asarray(a["rotation"]), np.asarray(b["rotation"])
        q = x + y if x @ y >= 0 else x - y
        result["rotation"] = (q / np.linalg.norm(q)).tolist()
    return result


def select(body, base, mode):
    """Preserve order and scores. Match non-routed boxes within a frame only."""
    names = base_classes(mode)
    out = [b for b in body if b["detection_name"] not in names]
    hits = 0
    if mode in GEOMETRY:
        left, right = defaultdict(list), defaultdict(list)
        for i, box in enumerate(out):
            left[box["detection_name"]].append(i)
        for box in base:
            right[box["detection_name"]].append(box)
        for name, ids in left.items():
            if not right[name] or (mode.startswith("cv_") and name != "construction_vehicle"):
                continue
            distances = cdist([out[i]["translation"][:2] for i in ids],
                              [b["translation"][:2] for b in right[name]])
            back = distances.argmin(axis=0)
            for row, col in enumerate(distances.argmin(axis=1)):
                if back[col] == row and distances[row, col] <= 1.0:
                    i = ids[row]
                    out[i] = refine(out[i], right[name][col], mode)
                    hits += 1
    out.extend(b for b in base if b["detection_name"] in names)
    return out, hits


def score(directory, path, digest, base, tokens, config, full, views, mode):
    from labeldistill.evaluation.tta_class_policy import checked_json
    from labeldistill.evaluation.tta_combinations import official_metrics
    from labeldistill.evaluators.det_evaluators import DetNuscEvaluator
    evaluator = DetNuscEvaluator(class_names=list(config.classes.names),
                                 data_root=str(p.ROOT / config.data.root), output_dir=str(directory))
    body = checked_json(path, digest)
    if (body["meta"] != base["meta"] or set(tokens) != body["results"].keys()
            or set(tokens) != base["results"].keys() or len(set(tokens)) != (6019 if full else 8)):
        raise ValueError("input coverage or modality mismatch")
    total = hits = 0
    for token in tokens:
        rows, n = select(body["results"][token], base["results"][token], mode)
        if (len(rows) > evaluator.eval_detection_configs.max_boxes_per_sample
                or any(b["sample_token"] != token for b in rows)):
            raise ValueError(f"invalid boxes for {token}")
        body["results"][token] = rows
        total += len(rows)
        hits += n
    if not total or (full and mode in GEOMETRY and not hits):
        raise ValueError("no predictions or no geometry matches")
    directory.mkdir(parents=True, exist_ok=False)
    dest = directory / "results_nusc.json"
    with dest.open("w") as f:
        json.dump(body, f, allow_nan=False, separators=(",", ":"))
    del body
    result = dict(samples=len(tokens), boxes=total, matches=hits, mode=mode,
                  constituent_views=views, b0_classes=base_classes(mode),
                  results_sha256=p.sha256(dest), body_sha256=digest)
    if full:
        evaluator._evaluate_single(str(dest))
        result.update(official_metrics(directory, config))
        result["delta_E51_pp"] = 100 * (result["NDS"] - 0.5714509143051242)
    p.save_json(directory / "val_audit.json", result)
    return result


def finish(summary, out, tokens, config, cache, digest, base_hash):
    from labeldistill.evaluation.tta_class_policy import checked_json
    base = checked_json(cache / "groups/B0/results_nusc.json", base_hash)
    results = {}
    for name, audit in summary["groups"].items():
        path = out / "groups" / name / "results_nusc.json"
        for mode in POLICIES[name]:
            key = f"{name}_{mode}"
            results[key] = score(out / "groups" / key, path, audit["results_sha256"],
                                 base, tokens, config, summary["full_val"],
                                 audit["constituent_views"], mode)
    summary.update(cache=str(cache), cache_metadata_sha256=digest, b0_sha256=base_hash,
                   pair_metadata_sha256=PAIR_DIGEST if summary["full_val"] else SMOKE_DIGEST,
                   intermediates=summary["groups"], groups=results)
    if summary["full_val"]:
        summary["ranking_by_nds"] = sorted(
            results, key=lambda k: (-results[k]["NDS"], -results[k]["mAP"],
                                    len(results[k]["constituent_views"])))


if __name__ == "__main__":
    p.main(e51=True, e52=True)
