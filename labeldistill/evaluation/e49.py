"""E49: evaluate E48-E epoch 30, with the same history as training."""
from pathlib import Path

from labeldistill.evaluation import tta_pipeline as pipeline
from labeldistill.evaluation.tta_core import GROUPS

RUN = "e48_e_20261212_215004"
CHECKPOINT = Path("/mnt/nas_data/guqiupeng/checkpoint_nes") / RUN / "epoch_29.ckpt"
CHECKPOINT_SHA256 = "989509ebbdf3703fba4411c61a583e5f5ff0e89ec9303f9440f01f4b21b1b08c"
SOURCE_CONFIG = pipeline.OUTPUT_ROOT.parent / RUN / "resolved_config.yaml"
SOURCE_CONFIG_SHA256 = "955a18ab7f5027a6a596b7ec1db7c7960a4183ace567189c14cebf18d3be2349"
MIX = ("A6", "A9", "A11")
SUFFIX = "_B0_ped_cone"


def groups():
    return {
        "B0": GROUPS["B0"],
        "A6": GROUPS["R3"] + GROUPS["F4"][1:],
        "A9": tuple(v for v in GROUPS["A11"] if v not in GROUPS["S3"][1:]),
        "A11": GROUPS["A11"],
    }


def validate(config):
    if (config.experiment.name != "e48_e"
            or list(config.data.key_idxes) != [-1, -4, -6, -8]
            or config.data.train_history_fallback != "previous_valid"):
        raise ValueError("E48-E configuration or history policy mismatch")


def rank(results):
    sizes = {"B0": 1, **{k + SUFFIX: len(groups()[k]) for k in MIX}}
    if results.keys() != sizes.keys():
        raise ValueError("incomplete E49 comparison")
    return sorted(results, key=lambda k: (-results[k]["NDS"], -results[k]["mAP"], sizes[k]))


def finish(summary, out, tokens, config):
    from labeldistill.evaluation.tta_class_policy import (
        B0_CLASSES, checked_json, evaluate_mixed)
    from labeldistill.evaluation.tta_combinations import official_metrics
    results = summary["groups"]
    # Keep unscored bodies for auditing; only B0 and three routed sets compete.
    summary["intermediates"] = {body: results.pop(body) for body in MIX}
    base = checked_json(out / "groups/B0/results_nusc.json", results["B0"]["results_sha256"])
    for body in MIX:
        name = body + SUFFIX
        directory = out / "groups" / name
        result = evaluate_mixed(directory, out / "groups" / body / "results_nusc.json",
                                summary["intermediates"][body]["results_sha256"],
                                base, tokens, config,
                                summary["full_val"])
        result.update(output_dir=str(directory), constituent_views=groups()[body],
                      b0_classes=B0_CLASSES)
        pipeline.save_json(directory / "val_audit.json", result)
        results[name] = result
    if summary["full_val"]:
        for name, result in results.items():
            audited = official_metrics(out / "groups" / name, config)
            if any(result[k] != v for k, v in audited.items()):
                raise ValueError(f"metrics mismatch: {name}")
            result["delta_vs_B0_pp"] = {
                k: 100 * (result[k] - results["B0"][k]) for k in ("NDS", "mAP")}
        summary["ranking_by_nds"] = rank(results)
        summary["B0_delta_vs_E48_pp"] = {
            k: 100 * (results["B0"][k] - ref) for k, ref in
            (("mAP", 0.46756093178829056), ("NDS", 0.5646603244486662))}


if __name__ == "__main__":
    pipeline.main(e49=True)
