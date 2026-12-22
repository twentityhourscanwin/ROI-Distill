"""E54: measure separable class errors and re-evaluate class-specific six-view policies."""
import argparse
from collections import defaultdict
import json
import math
import multiprocessing as mp
import os
from pathlib import Path

from labeldistill.evaluation import e49, e53, tta_pipeline as p
from labeldistill.evaluation.tta_class_policy import checked_json

TAG = "exp/e54-class-motion-20261222"
PRIOR = p.OUTPUT_ROOT / "e53_E_20261222"
DIGEST = "04ad1f9438597dff0c16f3bdaa56fe49afe5fc5c0fd3b4aec21ffa8d33aef4bf"
WEIGHTS = (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100)
MOVING = ("car", "truck", "bus", "construction_vehicle", "motorcycle", "bicycle")
YAW = MOVING + ("barrier",)
FIELDS = tuple(c + ".vel_err" for c in MOVING) + tuple(c + ".orient_err" for c in YAW)
BASE = dict.fromkeys(FIELDS, 25)
SPECIAL = {"cv": ("construction_vehicle.orient_err", 100),
           "bike": ("bicycle.orient_err", 0), "barrier": ("barrier.orient_err", 0)}


def probes():
    # Offset each coordinate independently. Each class/field sees every value once.
    return {f"scan_{i:02d}": {key: WEIGHTS[(i + 5*j) % len(WEIGHTS)]
                              for j, key in enumerate(FIELDS)} for i in range(len(WEIGHTS))}


def optimum(curves, allowed=WEIGHTS):
    return {k: min(allowed, key=lambda w: (curves[k][w], abs(w-25), w)) for k in FIELDS}


def confirm(curves):
    jobs = {}

    def add(name, policy):
        if len(jobs) < 16 and policy not in jobs.values():
            jobs[name] = policy

    for mask in range(8):
        names = [key for i, key in enumerate(SPECIAL) if mask & (1 << i)]
        add("_".join(names) or "baseline", BASE | dict(SPECIAL[k] for k in names))
    best = optimum(curves)
    vel = BASE | {k: w for k, w in best.items() if k.endswith(".vel_err")}
    add("velocity", vel)
    add("orientation", BASE | {k: w for k, w in best.items() if k.endswith(".orient_err")})
    add("joint", best)
    add("coarse", optimum(curves, (0, 25, 50, 100)))
    # Only replace a weight when its estimated NDS increase is at least 0.001 point.
    gains = {k: (curves[k][25]-curves[k][best[k]]) * 10 /
             (8 if k.endswith(".vel_err") else 9) for k in FIELDS}
    add("sparse", BASE | {k: best[k] for k in FIELDS if gains[k] >= .001})
    for key in ("cv", "cv_bike", "cv_bike_barrier"):
        add("velocity_" + key, vel | {k: w for k, w in jobs[key].items() if w != 25})
    for k in sorted(FIELDS, key=gains.get, reverse=True):
        add("reset_" + k.replace(".", "_"), best | {k: 25})
    for k in FIELDS:
        add("half_" + k.replace(".", "_"), BASE | {k: 50})
    return jobs


def recipes(weights):
    if set(weights) != set(FIELDS) or any(w not in WEIGHTS for w in weights.values()):
        raise ValueError("incomplete or invalid class weights")
    return {name: e53.Recipe("six", "all", weights.get(name + ".vel_err", 25),
                             weights[name + ".orient_err"]) for name in YAW}


def select(six, base, by_class):
    """Reuse the same classwise mutual-neighbor rule and preserve exact E53 order."""
    rows = [a for a in six if a["detection_name"] not in e53.B0]
    ids, refs = defaultdict(list), defaultdict(list)
    for i, a in enumerate(rows):
        ids[a["detection_name"]].append(i)
    for b in base:
        refs[b["detection_name"]].append(b)
    hits = 0
    for name, indices in ids.items():
        if not refs[name]:
            continue
        selected, n = e53.select([rows[i] for i in indices], refs[name], (), by_class[name])
        for i, box in zip(indices, selected, strict=True):
            rows[i] = box
        hits += n
    rows.extend(b for b in base if b["detection_name"] in e53.B0)
    return rows, hits


def errors(metrics):
    out = {}
    for k in FIELDS:
        name, field = k.split(".")
        out[k] = metrics["label_tp_errors"][name][field]
    if not all(math.isfinite(v) for v in out.values()):
        raise ValueError("missing TP errors")
    return out


def reference():
    prior = checked_json(PRIOR / "summary.json", DIGEST)
    if prior["status"] != "complete" or not prior["full_val"]:
        raise ValueError("incomplete E53")
    refs = {}
    for w in (0, 25, 50, 100):
        name = f"six_all_v{w}_y{w}"
        row = prior["groups"][name]
        metric = checked_json(PRIOR / name / "metrics_summary.json", row["metrics_sha256"])
        refs[w] = errors(metric)
    return prior["groups"]["six_all_v25_y25"], refs


def score(folder, weights):
    from labeldistill.evaluation import tta_combinations as c
    tokens, config, info, cache, _, _ = CONTEXT
    by_class = recipes(weights)
    base = checked_json(cache / "groups/B0/results_nusc.json", info["b0_sha256"])
    body = checked_json(Path(info["body"]), info["result"]["body_sha256"])
    if (body["meta"] != base["meta"] or set(tokens) != body["results"].keys()
            or set(tokens) != base["results"].keys()):
        raise ValueError("input coverage or modality mismatch")
    evaluator = c.DetNuscEvaluator(class_names=list(config.classes.names),
                                    data_root=str(p.ROOT / config.data.root), output_dir=str(folder))
    hits = total = 0
    for token in tokens:
        rows, n = select(body["results"][token], base["results"][token], by_class)
        e53.check_rows(rows, token, evaluator.eval_detection_configs.max_boxes_per_sample)
        body["results"][token] = rows
        hits += n
        total += len(rows)
    if total != info["result"]["boxes"] or not hits:
        raise ValueError("box count or geometry mismatch")
    dest = folder / "results_nusc.json"
    with dest.open("x") as stream:
        json.dump(body, stream, allow_nan=False, separators=(",", ":"))
    del body, base
    r = dict(weights=weights, samples=len(tokens), boxes=total, matches=hits,
             results_sha256=p.sha256(dest))
    if info["full_val"]:
        if weights == BASE and r["results_sha256"] != REF["results_sha256"]:
            raise ValueError("E53 predictions changed")
        evaluator._evaluate_single(str(dest))
        r.update(c.official_metrics(folder, config))
        r["errors"] = errors(checked_json(folder / "metrics_summary.json", r["metrics_sha256"]))
        if (r["class_AP"] != REF["class_AP"] or r["mAP"] != REF["mAP"]
                or any(r["tp_errors"][k] != REF["tp_errors"][k]
                       for k in ("trans_err", "scale_err", "attr_err"))):
            raise ValueError("protected metrics changed")
    return r


def run(job):
    out, name, weights = job
    folder = out / name
    folder.mkdir()
    with (folder / "run.log").open("x") as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
        r = score(folder, weights)
        p.save_json(folder / "val_audit.json", r)
        return name, r


def measure(results, refs):
    curves = {k: {} for k in FIELDS}
    for name, weights in probes().items():
        for key, w in weights.items():
            val = results[name]["errors"][key]
            if w in refs and abs(val - refs[w][key]) > 1e-12:
                raise ValueError(f"overlap changed: {key} at {w}")
            curves[key][w] = val
    return curves


def verify(r, curves):
    predicted = REF["NDS"]
    for k, w in r["weights"].items():
        if abs(r["errors"][k] - curves[k][w]) > 1e-12:
            raise ValueError(f"unexpected class interaction: {k}")
        predicted += (curves[k][25] - curves[k][w]) / (80 if k.endswith(".vel_err") else 90)
    if abs(r["NDS"] - predicted) > 1e-10:
        raise ValueError("predicted NDS does not match the official value")


def main():
    global CONTEXT, REF
    from labeldistill.evaluation import tta_combinations as c
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 17), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    commit = c.git("rev-parse", "HEAD")
    if not args.smoke and (c.git("diff", "HEAD") or c.git("rev-parse", TAG+"^{commit}") != commit):
        raise ValueError("expected clean E54 release")
    CONTEXT = e53.inputs(args.smoke)
    REF, refs = reference()
    out = p.unique_output(args.output_dir)
    state = dict(status="running", started=p.now(), full_val=not args.smoke, commit=commit,
                 checkpoint=str(e49.CHECKPOINT), val_sha256=c.VAL_INFO_SHA256,
                 e52=CONTEXT[2], e53_digest=DIGEST, workers=args.workers, groups={})
    results = state["groups"]
    path = out / "summary.json"
    p.save_json(path, state)
    jobs = probes()
    try:
        for phase in ("scan", "confirm"):
            if phase == "confirm":
                if args.smoke:
                    curves = {k: {w: abs(w-40) for w in WEIGHTS} for k in FIELDS}
                else:
                    curves = measure(results, refs)
                    state["curves"] = curves
                jobs = confirm(curves)
            if len(jobs) != 16:
                raise ValueError("incomplete phase")
            state[phase] = jobs
            p.save_json(path, state)
            work = [(out, name, weights) for name, weights in jobs.items()]
            with mp.get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
                for name, row in pool.imap_unordered(run, work, chunksize=1):
                    results[name] = row
                    p.save_json(path, state)
                    print(p.now(), name, len(results), row.get("NDS"), flush=True)
        if not args.smoke:
            for row in results.values():
                verify(row, curves)
            state["ranking"] = sorted(results, key=lambda k: (-results[k]["NDS"], k))
        state["status"] = "complete"
    except BaseException as exc:
        state.update(status="failed", error=repr(exc))
        raise
    finally:
        state["finished"] = p.now()
        p.save_json(path, state)


if __name__ == "__main__":
    main()
