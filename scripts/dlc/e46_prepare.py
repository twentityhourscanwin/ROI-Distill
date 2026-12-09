"""为 E46 生成不可变的 train-only 教师计数和分布式训练计划。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from labeldistill.datasets.e46_sampling import build_plan


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def finish_plan(output, *, frames, epochs, budget, seed, classes, train_hash, teacher_hash):
    output = Path(output)
    if any((output / name).exists() for name in ('manifest.json', 'plan.npy')):
        raise FileExistsError(f'采样计划已存在: {output}')
    meta = json.loads((output / 'metadata.json').read_text())
    expected = dict(complete=True, full_train=True, count=frames, class_names=list(classes),
                    train_info_sha256=train_hash, teacher_sha256=teacher_hash)
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f'教师计数身份不匹配: {key}')
    hashes = {name: digest(output / name) for name in ('tokens.json', 'counts.npy')}
    if hashes['tokens.json'] != meta['tokens_sha256'] or hashes['counts.npy'] != meta['counts_sha256']:
        raise ValueError('教师计数文件校验失败')
    tokens = json.loads((output / 'tokens.json').read_text())
    counts = np.load(output / 'counts.npy', allow_pickle=False)
    if (not isinstance(tokens, list) or len(tokens) != frames or
            not all(isinstance(token, str) and token for token in tokens) or
            len(set(tokens)) != frames or counts.shape != (frames, len(classes))):
        raise ValueError('训练索引不完整或顺序字段有误')
    plan = build_plan(counts, epochs=epochs, budget=budget, seed=seed)
    with (output / 'plan.npy').open('xb') as stream:
        np.save(stream, plan, allow_pickle=False)
    hashes['plan.npy'] = digest(output / 'plan.npy')
    hist = np.bincount(plan.ravel(), minlength=frames)
    manifest = dict(schema_version=1, frames=frames, epochs=epochs, budget=budget, seed=seed,
                    hashes=hashes, class_names=list(classes), teacher_sha256=teacher_hash,
                    train_info_sha256=train_hash, metadata_sha256=digest(output / 'metadata.json'),
                    exposure_by_class=(hist @ counts.astype(np.int64)).tolist(),
                    covered_frames=int(np.count_nonzero(hist)))
    temporary = output / 'manifest.partial.json'
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    temporary.rename(output / 'manifest.json')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    from labeldistill.config import load_and_resolve_config
    cfg = load_and_resolve_config(str(args.config), [], project_root=str(root)).config
    if (cfg.experiment.name != 'e46_matched_object_sampling' or cfg.data.split != 'train' or
            int(cfg.runtime.gpus) != 16 or int(cfg.runtime.num_nodes) != 1):
        raise ValueError('E46 仅接受单机 16 卡正式训练集配置')
    train_info = Path(cfg.data.root) / cfg.data.train_info
    teacher = Path(cfg.teacher.checkpoint)
    train_hash, teacher_hash = digest(train_info), digest(teacher)
    if (train_hash != '4f38ffbf47c3225bab1ae4b42be81700475887e766db97cd675ad39eba2ad8b1' or
            teacher_hash != '850d60f7a3894000153e9479e3d67869d55f74ae94aa73abc945a7f5cdd72ddb'):
        raise ValueError('数据或冻结教师与本次对照的输入身份不符')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
               '--nproc-per-node', str(cfg.runtime.gpus), str(root / 'scripts/dlc/e46_capture.py'),
               '--config', str(args.config.resolve()), '--output', str(output)]
    print('capture', json.dumps(command), flush=True)
    subprocess.run(command, cwd=root, check=True)
    manifest = finish_plan(output, frames=28130, epochs=int(cfg.runtime.max_epochs), budget=28096,
                           seed=int(cfg.experiment.seed), classes=list(cfg.classes.names),
                           train_hash=train_hash, teacher_hash=teacher_hash)
    print('sampling', json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
