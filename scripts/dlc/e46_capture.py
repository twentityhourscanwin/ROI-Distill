"""在固定 train 点云视图上记录冻结教师的逐帧匹配对象数。"""
import argparse
import hashlib
import json
import os
import subprocess
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
TRAIN_SHA = '4f38ffbf47c3225bab1ae4b42be81700475887e766db97cd675ad39eba2ad8b1'
TEACHER_SHA = '850d60f7a3894000153e9479e3d67869d55f74ae94aa73abc945a7f5cdd72ddb'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def count_matches(labels, matched, n_classes):
    if (labels.ndim != 1 or labels.shape != matched.shape or matched.dtype != bool
            or labels.dtype.kind not in 'iu' or np.any((labels < 0) | (labels >= n_classes))):
        raise ValueError('匹配标记与 GT 类别不一致')
    return np.bincount(labels[matched], minlength=n_classes)


def merge_shards(paths, tokens, n_classes, identity):
    if len(set(tokens)) != len(tokens) or not all(isinstance(t, str) and t for t in tokens):
        raise ValueError('训练索引含空 token 或重复 token')
    counts = np.zeros((len(tokens), n_classes), dtype=np.int64)
    for rank, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as shard:
            ix = np.arange(rank, len(tokens), len(paths))
            rows = shard['counts']
            if (str(shard['identity'].item()) != identity
                    or not np.array_equal(shard['indices'], ix)
                    or shard['tokens'].tolist() != [tokens[i] for i in ix]
                    or rows.shape != (len(ix), n_classes)
                    or rows.dtype != np.int64 or np.any(rows < 0)):
                raise ValueError(f'计数分片身份、顺序或计数无效: {path}')
            counts[ix] = rows
    return counts


class TeacherCapture:
    def __init__(self, bundle, device):
        from mmdet3d.models.data_preprocessors.voxelize import VoxelizationByGridShape
        from mmdet3d.registry import MODELS
        from labeldistill.builders.experiment_builder import build_experiment
        from labeldistill.datasets.nusc_det_dataset_lidar import NuscDetDataset
        from labeldistill.models.teacher_proposal_decoder import TeacherProposalDecoder
        from labeldistill.presets import build_j4_model_configs

        cfg = bundle.config
        self.device = device
        self.seed = int(cfg.experiment.seed)
        self.classes = list(cfg.classes.names)
        self.dataset_root = ROOT / cfg.data.root
        self.train_info = self.dataset_root / cfg.data.train_info
        self.checkpoint = ROOT / cfg.teacher.checkpoint
        if (cfg.data.split != 'train' or cfg.data.use_cbgs
                or digest(self.train_info) != TRAIN_SHA or digest(self.checkpoint) != TEACHER_SHA):
            raise ValueError('要求 E37 的原始 train 索引及冻结教师权重')
        models = build_j4_model_configs(cfg)
        self.dataset = NuscDetDataset(
            ida_aug_conf=models.ida_aug, bda_aug_conf=models.bda_aug, classes=self.classes,
            data_root=str(self.dataset_root), info_paths=str(self.train_info),
            is_train=True, use_cbgs=False, img_conf=models.img,
            key_idxes=list(cfg.data.key_idxes), return_lidar=True,
            history_fallback=cfg.data.train_history_fallback)
        self.matcher = build_experiment(
            bundle, model_cls=lambda *args, **kwargs: None,
            experiment_cls=lambda **kwargs: SimpleNamespace(**kwargs)).matcher.to(device).eval()
        config = deepcopy(models.teacher)
        self.voxelizer = VoxelizationByGridShape(**config.pop('voxel_layer')).to(device).train()
        self.detector = MODELS.build(config)
        weights = torch.load(self.checkpoint, map_location='cpu', weights_only=False)['state_dict']
        prefix = cfg.teacher.checkpoint_prefix
        self.detector.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})
        self.detector.requires_grad_(False).to(device).eval()
        self.decoder = TeacherProposalDecoder(**models.teacher_proposal).to(device).eval()

    @torch.inference_mode()
    def count(self, i):
        # 教师仅消费当前帧的点云与其 sweeps；图像、深度和历史图像不参与匹配。
        data = self.dataset
        info = data.infos[i]
        np.random.seed((self.seed + i) % 2**32)
        boxes, labels = data.get_gt(info, data.choose_cams())
        points = data.get_lidar_points(
            [[info['lidar_infos'], *info['lidar_sweeps']]], torch.eye(3),
            data.sample_lidar_augmentation())[0].to(self.device)
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            voxels, coords, sizes = self.voxelizer(points)
            coords = torch.nn.functional.pad(coords, (1, 0), value=0)
            net = self.detector
            x = net.pts_voxel_encoder(voxels, sizes, coords)
            x = net.pts_middle_encoder(x, coords, 1)
            preds = net.pts_bbox_head(net.pts_neck(net.pts_backbone(x)))
            proposals = self.decoder(preds)
        matched = self.matcher(proposals, [boxes.to(self.device)], [labels.to(self.device)],
                               bda_mats=torch.eye(4, device=self.device).unsqueeze(0))
        mask = matched.matched_mask[0]
        if (mask & ~matched.effective_gt_mask[0]).any():
            raise ValueError('存在无效 GT 的匹配')
        return count_matches(labels.numpy(), mask.cpu().numpy(), len(self.classes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, help='仅用于短测，产物不可用于正式训练')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit 必须为正整数')
    from labeldistill.config import load_and_resolve_config

    root = args.output.resolve()
    rank, world, local = [int(os.getenv(k, v)) for k, v in
                          [('RANK', 0), ('WORLD_SIZE', 1), ('LOCAL_RANK', 0)]]
    torch.cuda.set_device(local)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if world > 1:
        torch.distributed.init_process_group('gloo', timeout=timedelta(hours=4))
    def sync():
        if world > 1:
            torch.distributed.barrier()

    shard_dir = root / 'capture-shards'
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        if any((root / f).exists() for f in ('counts.npy', 'tokens.json', 'metadata.json')):
            raise FileExistsError(f'不能覆盖已有索引: {root}')
        shard_dir.mkdir()
    sync()
    bundle = load_and_resolve_config(args.config, [], project_root=str(ROOT))
    runtime = TeacherCapture(bundle, torch.device('cuda', local))
    all_tokens = [x['sample_token'] for x in runtime.dataset.infos]
    if len(all_tokens) != 28130 or len(set(all_tokens)) != len(all_tokens):
        raise ValueError('E37 train 样本数或 token 唯一性不符')
    tokens = all_tokens[:args.limit]
    identity = dict(train_info_sha256=TRAIN_SHA, teacher_sha256=TEACHER_SHA,
                    class_names=runtime.classes, seed=runtime.seed, count=len(tokens),
                    full_train=args.limit is None, view='identity_bda_train_voxel_cap_seed_plus_index',
                    config_sha256=[digest(Path(p)) for p in bundle.config_chain],
                    capture_sha256=digest(Path(__file__)),
                    git_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip())
    identity_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    ix = np.arange(rank, len(tokens), world, dtype=np.int64)
    counts = np.empty((len(ix),len(runtime.classes)), dtype=np.int64)
    for j, i in enumerate(ix):
        counts[j] = runtime.count(int(i))
        if (j + 1) % 128 == 0:
            print(f'rank {rank}: {j+1}/{len(ix)}', flush=True)
    paths = [shard_dir / f'{k}.npz' for k in range(world)]
    with paths[rank].open('xb') as f:
        np.savez(f, indices=ix, counts=counts, tokens=np.asarray([tokens[i] for i in ix],dtype=str),
                 identity=identity_key)
    sync()
    if rank == 0:
        result = merge_shards(paths, tokens, len(runtime.classes), identity_key)
        with (root/'counts.npy').open('xb') as f:
            np.save(f, result, allow_pickle=False)
        with (root/'tokens.json').open('x') as f:
            json.dump(tokens, f)
        identity.update(complete=True, tokens_sha256=digest(root/'tokens.json'),
                        counts_sha256=digest(root/'counts.npy'), world_size=world)
        with (shard_dir/'metadata.json').open('x') as f:
            json.dump(identity, f, indent=2)
        os.replace(shard_dir/'metadata.json', root/'metadata.json')
        print(f'已生成计数 {result.shape}，匹配对象 {result.sum()}，目录 {root}', flush=True)
    sync()
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
