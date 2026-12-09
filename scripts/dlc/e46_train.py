"""以固定教师匹配计划训练，其余模型、诊断和普通权重与基线共用实现。"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from student_pipeline import file_sha


def load_plan(directory, digest, *, epochs, seed, replicas, batch_size, class_names):
    path = directory / 'manifest.json'
    if file_sha(path) != digest:
        raise ValueError('sampling manifest hash mismatch')
    manifest = json.loads(path.read_text())
    if manifest['class_names'] != list(class_names):
        raise ValueError('sampling class names or order differ from training')
    for name in ('plan.npy', 'tokens.json', 'counts.npy'):
        if file_sha(directory / name) != manifest['hashes'][name]:
            raise ValueError(f'sampling artifact hash mismatch: {name}')
    tokens = json.loads((directory / 'tokens.json').read_text())
    if (not isinstance(tokens, list) or not tokens
            or not all(isinstance(t, str) and t for t in tokens)
            or len(set(tokens)) != len(tokens)):
        raise ValueError('invalid or duplicated sample tokens')
    frames = len(tokens)
    # Match DistributedSampler(drop_last=False) then DataLoader(drop_last=True).
    per_rank = (frames + replicas - 1) // replicas
    budget = (per_rank // batch_size) * replicas * batch_size
    expected = dict(schema_version=1, epochs=epochs, budget=budget, seed=seed, frames=frames)
    if budget <= 0 or any(manifest[k] != v for k, v in expected.items()):
        raise ValueError(f'sampling manifest does not match training budget: {expected}')
    plan = np.load(directory / 'plan.npy', mmap_mode='r', allow_pickle=False)
    counts = np.load(directory / 'counts.npy', mmap_mode='r', allow_pickle=False)
    if (plan.dtype.kind not in 'iu' or plan.shape != (epochs, budget)
            or plan.min() < 0 or plan.max() >= frames):
        raise ValueError('invalid sampling plan shape or frame index')
    if (counts.dtype.kind not in 'iu' or counts.shape != (frames, len(class_names))
            or counts.min() < 0):
        raise ValueError('invalid matched-object count table')
    return plan, tokens


def attach_sampler(loader, plan, tokens, rank, replicas):
    from labeldistill.datasets.e46_sampling import E46Sampler

    if [record['sample_token'] for record in loader.dataset.infos] != tokens:
        raise ValueError('train sample token order differs from matched-object index')
    return DataLoader(loader.dataset, batch_size=loader.batch_size,
                      num_workers=loader.num_workers, collate_fn=loader.collate_fn,
                      drop_last=loader.drop_last,
                      sampler=E46Sampler(plan, rank, replicas))


def main():
    from pytorch_lightning import seed_everything

    from labeldistill.builders import build_experiment, build_trainer
    from labeldistill.config import load_training_bundle, save_config_artifacts
    from labeldistill.experiments import J4Experiment

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--sampling-manifest-sha', required=True)
    parser.add_argument('overrides', nargs='*')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    bundle = load_training_bundle(args.config, args.overrides, root)
    config = bundle.config
    if (config.experiment.name != 'e46_matched_object_sampling' or config.data.split != 'train'
            or config.data.use_cbgs or config.runtime.resume_from is not None):
        raise ValueError('Expected E46 from-scratch training with unresampled train infos')
    seed_everything(config.experiment.seed, workers=True)
    directory = Path(config.runtime.output_dir) / 'sampling'
    replicas = config.runtime.gpus * config.runtime.num_nodes
    plan, tokens = load_plan(
        directory, args.sampling_manifest_sha, epochs=config.runtime.max_epochs,
        seed=config.experiment.seed, replicas=replicas,
        batch_size=config.runtime.batch_size_per_device, class_names=list(config.classes.names))
    if int(os.environ.get('LOCAL_RANK', '0')) == 0:
        manifest = json.loads((directory / 'manifest.json').read_text())
        info_path = Path(config.data.root) / config.data.train_info
        if (manifest['train_info_sha256'] != file_sha(info_path)
                or manifest['teacher_sha256'] != file_sha(config.teacher.checkpoint)):
            raise ValueError('Training infos or frozen teacher differ from sampling manifest')
        save_config_artifacts(bundle)
        print(f'sampling_manifest={directory / "manifest.json"} sha256={args.sampling_manifest_sha}',
              flush=True)

    class MatchedExperiment(J4Experiment):
        def train_dataloader(self):
            # EMA inspects the dataset before process-group initialization.
            # Once training starts Lightning sets the epoch on this sampler.
            dist = torch.distributed
            rank, world = ((dist.get_rank(), dist.get_world_size()) if dist.is_initialized()
                           else (0, 1))
            if dist.is_initialized() and world != replicas:
                raise ValueError(f'E46 DDP world size {world} differs from {replicas}')
            return attach_sampler(super().train_dataloader(), plan, tokens, rank, world)

    experiment = build_experiment(bundle, experiment_cls=MatchedExperiment)
    trainer = build_trainer(config, experiment)
    trainer.fit(experiment)


if __name__ == '__main__':
    main()
