"""E48 单组训练与独立逐轮验证。只对全新、固定版本的运行开放。"""
import argparse
from contextlib import contextmanager
import fcntl
import importlib
import math
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from omegaconf import OmegaConf

from student_pipeline import (
    PipelineInterrupted, StageFailed, StudentPipeline, atomic_json, file_sha, interruption_signals,
)

ROOT = Path(__file__).resolve().parents[2]
NAS = Path("/mnt/nas_data/guqiupeng/ROI_LABEL_DISTILL")
WEIGHTS = NAS.parent / "checkpoint_nes"
OUTPUT = NAS / "outputs"
HISTORY = dict(b=[-1, -2, -3, -4], c=[-1, -2, -4, -8],
               d=[-1, -2, -4, -6], e=[-1, -4, -6, -8])
MILES = [6, 12, 18, *range(24, 37)]
RESULTS = ("results_nusc.json", "metrics_summary.json", "metrics_details.json",
           "val_audit.json", "resolved_config.yaml")
VAL = ["runtime.gpus=16", "runtime.num_nodes=1", "runtime.batch_size_per_device=4",
       "runtime.limit_test_batches=null", "evaluation.run_metrics=true"]


def check_history(group, offsets):
    if offsets != HISTORY[group]:
        raise ValueError(f"历史下标不匹配 {group}: {offsets}")


def read(path):
    return json.loads(path.read_text())


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"身份或内容漂移 {path}")
    else:
        atomic_json(path, value)


@contextmanager
def lock(directory):
    with (directory / ".lock").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def stage(directory, name, args, heartbeat=None):
    command = [sys.executable, "-u", *map(str, args)]
    atomic_json(directory / f"{name}.json", dict(argv=command, start=time.time()))
    print(directory, command, flush=True)
    code = 1
    job = None
    try:
        with (directory / f"{name}.log").open("xb") as log:
            job = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
            while job.poll() is None:
                if heartbeat:
                    heartbeat.touch()
                try:
                    job.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    continue
            if job.returncode:
                raise StageFailed(name, job.returncode)
            code = 0
    except BaseException as exc:
        if isinstance(exc, (StageFailed, PipelineInterrupted)):
            code = exc.code
        if job is not None:
            errors = StudentPipeline(ROOT)._stop_group(job)
            if errors:
                atomic_json(directory / f"{name}.cleanup.json", errors)
        raise
    finally:
        (directory / f"{name}.exitcode").write_text(f"{code}\n")


def progress(weights):
    try:
        target = Path(os.readlink(weights / "last.ckpt"))
    except FileNotFoundError:
        return 0
    except OSError as exc:
        raise ValueError("last.ckpt 不是可确认的符号链接") from exc
    path = weights / target
    match = re.fullmatch(r"epoch_(\d\d)\.ckpt", path.name)
    if (not match or path.parent != weights or path.is_symlink()
            or not path.is_file() or int(match[1]) >= 36):
        raise ValueError(f"拒绝异常权重链接 {target}")
    return int(match[1]) + 1


def publish(directory, path, epoch, config, steps):
    import torch

    if path.is_symlink() or path.name != f"epoch_{epoch-1:02d}.ckpt":
        raise ValueError(path)
    digest = file_sha(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if (ckpt["epoch"] != epoch - 1 or ckpt["global_step"] != epoch * steps
            or ckpt["labeldistill_resolved_config"] != config or not ckpt["state_dict"]
            or file_sha(path) != digest):
        raise ValueError(f"权重身份不匹配 {path}")
    record = dict(path=str(path), sha256=digest, epoch=epoch, step=epoch * steps)
    immutable(directory / "ready.json", record)
    return record


def attempt(directory):
    for i in range(1, 1000):
        path = directory / f"attempt_{i:03d}"
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path
    raise RuntimeError(directory)


def receipt(directory):
    return {name: file_sha(directory / name) for name in
            (*RESULTS, "eval.exitcode", "verify.exitcode", "eval.json", "verify.json")}


def train_status(control, code):
    if code is not None and code != 0:
        raise StageFailed(str(control), code)
    if code is None and time.time() - (control / "heartbeat").stat().st_mtime > 1800:
        raise TimeoutError("训练进程失联")


def evaluate(directory, saved, path, overrides):
    stage(directory, "eval", ["scripts/dlc/evaluate_history.py",
                              "--history-fallback", "previous_valid",
                              "--config", saved, "--checkpoint", path,
                              "--output-dir", directory, *overrides])


def metrics(directory):
    audit = read(directory / "val_audit.json")
    summary = read(directory / "metrics_summary.json")
    details = read(directory / "metrics_details.json")
    tp = summary["tp_errors"]
    aps = summary["label_aps"]
    expected = {f"{label}:{dist}" for label in aps for dist in ("0.5", "1.0", "2.0", "4.0")}
    if (audit["samples"] != 6019 or audit["mAP"] != summary["mean_ap"]
            or audit["NDS"] != summary["nd_score"] or len(tp) != 5 or len(aps) != 10
            or set(details) != expected or not all(math.isfinite(x) for x in tp.values())
            or any(len(details[k]["precision"]) != 101 for k in expected)
            or any(len(v) != 4 or not all(math.isfinite(x) for x in v.values())
                   for v in aps.values())):
        raise ValueError(f"不完整的验证结果 {directory}")
    return dict(**audit, tp_errors=tp, label_aps=aps)


def reconcile(dest, rows):
    for row in rows:
        weight = row["checkpoint"]
        directory = dest / f"epoch_{weight['epoch']-1:02d}"
        if (read(directory / "success.json") != row
                or read(directory / "ready.json") != weight
                or file_sha(weight["path"]) != weight["sha256"]
                or receipt(directory / row["attempt"]) != row["hashes"]):
            raise ValueError(f"末轮对账失败 {directory}")


def audit_epoch(directory, saved, path, epoch, manifest):
    cfg = manifest["config"]
    if (file_sha(saved) != manifest["saved_sha"]
            or file_sha(Path(cfg["data"]["root"]) / cfg["data"]["val_info"])
            != manifest["inputs"]["data/nuScenes/nuscenes_infos_val.pkl"]):
        raise ValueError("配置或验证集发生变化")
    directory.mkdir(exist_ok=True)
    ready = publish(directory, path, epoch, cfg, 220)
    success = directory / "success.json"
    if success.exists():
        current = directory / read(success)["attempt"]
    else:
        current = attempt(directory)
        evaluate(current, saved, path, VAL)
        stage(current, "verify", ["scripts/dlc/verify_convnext_val.py",
                                   "--config", saved, "--output-dir", current,
                                   "--expected-count", "6019"])
    if (file_sha(path) != ready["sha256"] or file_sha(saved) != manifest["saved_sha"]
            or any((current / f"{name}.exitcode").read_text().strip() != "0"
                   for name in ("eval", "verify"))):
        raise ValueError(f"评测身份或退出状态异常 {current}")
    row = dict(attempt=current.name, checkpoint=ready, hashes=receipt(current),
               config_sha256=manifest["saved_sha"], commit=manifest["commit"],
               **metrics(current))
    immutable(success, row)
    return row


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def identity(group, run_id):
    from labeldistill.config.run import load_training_bundle

    name = "e48_" + group
    recipe = f"configs/experiments/{name}.yaml"
    overrides = [f"runtime.run_id={run_id}", f"runtime.output_dir={OUTPUT/name}",
                 f"checkpoint.root_dir={WEIGHTS}", "runtime.gpus=16", "runtime.num_nodes=1",
                 "runtime.batch_size_per_device=4", "runtime.accumulate_grad_batches=2",
                 "runtime.max_epochs=36"]
    cfg = load_training_bundle(recipe, overrides, ROOT).config
    baseline = OUTPUT / "convnext_wide_depth_s0_20261117_012943/resolved_config.yaml"
    hashes = {
        str(baseline): "eb60209ddd456a8e2ac3d30cad1d4cb1a3589a48d134fddfffe709ccbe16dac6",
        "data/nuScenes/nuscenes_infos_train.pkl":
            "4f38ffbf47c3225bab1ae4b42be81700475887e766db97cd675ad39eba2ad8b1",
        "data/nuScenes/nuscenes_infos_val.pkl":
            "eb2b63510e2709e0d18bd4a478af0e92f10820c0c7eee6fae618448362aec36f",
        "ckpts/centerpoint_vox01_128x128_20e_10sweeps.pth":
            "850d60f7a3894000153e9479e3d67869d55f74ae94aa73abc945a7f5cdd72ddb",
        str(Path(os.environ["TORCH_HOME"]) / "hub/checkpoints/convnext_base-6075fbad.pth"):
            "6075fbad31c688f9ed013922a59daf0fc2f4dc12e6e43bc01fa840c7bd1ca2cd",
    }
    for path, expected in hashes.items():
        if file_sha(path) != expected:
            raise ValueError(path)
    ref = OmegaConf.load(baseline)
    ref.experiment.name = name
    ref.experiment.description = cfg.experiment.description
    ref.runtime.output_dir = str(OUTPUT / f"{name}_{run_id}")
    ref.runtime.run_id = run_id
    ref.data.key_idxes = HISTORY[group]
    ref.checkpoint.milestone_epochs = MILES
    check_history(group, list(cfg.data.key_idxes))
    config = OmegaConf.to_container(cfg, resolve=True)
    if config != OmegaConf.to_container(ref, resolve=True):
        raise ValueError("非预期的 E37 配置差异")
    scripts = [recipe, "scripts/dlc/e48.py", "scripts/dlc/evaluate_history.py",
               "scripts/dlc/student_pipeline.py", "scripts/dlc/verify_convnext_val.py",
               "tools/train.py", "tools/evaluate.py"]
    import hashlib
    digest = hashlib.sha256(OmegaConf.to_yaml(cfg, resolve=True).encode()).hexdigest()
    return dict(group=group, run_id=run_id, root=str(ROOT), commit=git("rev-parse", "HEAD"),
                files={p: file_sha(p) for p in scripts}, inputs=hashes, config=config,
                saved_sha=digest, train=["tools/train.py", "--config", recipe, *overrides],
                val=VAL, milestones=MILES)


def check_release(group):
    sha = git("rev-parse", "HEAD")
    if (Path.cwd() != ROOT or ROOT != NAS / "worktrees/e48" / group
            or git("rev-parse", "--abbrev-ref", "HEAD") != "HEAD"
            or git("rev-parse", f"refs/tags/exp/e48-{group}-20261212^{{commit}}") != sha
            or git("rev-parse", f"refs/heads/codex/e48-{group}") != sha
            or git("diff", "HEAD", "--name-only")
            or set(git("ls-files", "--others", "--exclude-standard").splitlines())
               - {"data", "ckpts"}):
        raise ValueError("非固定发布版本")
    for name in ("data", "ckpts"):
        shared = Path("/mnt/workspace/guqiupeng/code/ROI_LABEL_DISTILL") / name
        if not (ROOT / name).samefile(shared):
            raise ValueError(name)


def environment():
    import torch
    import pytorch_lightning as pl

    if pl.__version__ != "2.4.0" or torch.cuda.device_count() != 16:
        raise RuntimeError("需要 Lightning 2.4.0 和 16 卡")
    modules = ["labeldistill.config", "labeldistill.builders"]
    for kind in ("train", "inference"):
        name = f"voxel_pooling_{kind}"
        modules.append(f"labeldistill.ops.{name}.{name}_ext")
    files = {}
    for name in modules:
        path = Path(importlib.import_module(name).__file__).resolve()
        files[str(path.relative_to(ROOT))] = file_sha(path)
    return dict(python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
                lightning=pl.__version__, abi=torch._C._GLIBCXX_USE_CXX11_ABI, modules=files)


def watch(control, output, weights, dest, manifest):
    saved = output / "resolved_config.yaml"
    summary = dest / "val_summary.json"
    rows = []
    checked = False
    while True:
        end = control / "exit.json"
        code = read(end)["exit"] if end.exists() else None
        train_status(control, code)
        latest = progress(weights)
        if latest and not checked:
            if read(control / "build_identity.json") != environment():
                raise ValueError("训练与评测 ABI 或扩展不一致")
            checked = True
        if code == 0 and latest != MILES[-1]:
            raise ValueError(f"末轮权重缺失，最新轮次 {latest}")
        if len(rows) < len(MILES) and MILES[len(rows)] <= latest:
            epoch = MILES[len(rows)]
            key = f"epoch_{epoch-1:02d}"
            row = audit_epoch(dest / key, saved, weights / f"{key}.ckpt", epoch, manifest)
            rows.append(row)
            print(epoch, row["NDS"], row["mAP"], flush=True)
            atomic_json(dest / "progress.json", dict(results=rows, status="pending"))
        elif code == 0:
            if file_sha(saved) != manifest["saved_sha"]:
                raise ValueError("训练配置已变更")
            reconcile(dest, rows)
            immutable(summary, dict(results=rows, status="complete", last=rows[-1],
                                    commit=manifest["commit"], metric_scale="fraction_0_to_1"))
            return
        else:
            time.sleep(45)


def run(role, group, run_id, release):
    control = release / "train"
    name = f"e48_{group}_{run_id}"
    output, weights = OUTPUT / name, WEIGHTS / name
    dest = OUTPUT / "evaluation" / name
    if role == "train":
        control.mkdir()
        directory = control
        (control / "heartbeat").touch()
    else:
        dest.mkdir(parents=True, exist_ok=True)
        directory = dest
    with lock(directory), interruption_signals():
        record = directory if role == "train" else attempt(directory)
        code = 1
        try:
            check_release(group)
            manifest = identity(group, run_id)
            if manifest != read(release / "manifest.json"):
                raise ValueError("发布清单发生变化")
            if role == "train":
                if output.exists() or weights.exists() or list(ROOT.glob("labeldistill/ops/*/*.so")):
                    raise FileExistsError(name)
                stage(control, "build", ["setup.py", "build_ext", "--inplace"],
                      control / "heartbeat")
                immutable(control / "build_identity.json", environment())
                stage(control, "train", manifest["train"], control / "heartbeat")
            else:
                watch(control, output, weights, dest, manifest)
            code = 0
        except (StageFailed, PipelineInterrupted) as exc:
            code = exc.code
            raise SystemExit(code) from exc
        finally:
            atomic_json(record / "exit.json", dict(exit=code, end=time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["train", "val"])
    parser.add_argument("group", choices=HISTORY)
    args = parser.parse_args()
    run(args.role, args.group, os.environ["LABELDISTILL_RUN_ID"],
        NAS / "maintenance/e48" / args.group)
