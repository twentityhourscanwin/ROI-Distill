"""Config-driven J4 Lightning experiment."""

import math
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from mmengine.optim import build_optim_wrapper
from omegaconf import OmegaConf
from torch.optim.lr_scheduler import LambdaLR, MultiStepLR
from torch.utils.data.distributed import DistributedSampler

from labeldistill.datasets.nusc_det_dataset_lidar import NuscDetDataset, collate_fn
from labeldistill.experiments.image_optimizer_groups import ImageOptimizerGroups
from labeldistill.exps.nuscenes.base_exp import LabelDistillModel as BaseExperiment


class BudgetCBGSSampler(DistributedSampler):
    """Shuffle the full class pool, keeping the original DDP epoch budget."""

    def __init__(self, original_size, pool_size, num_replicas, rank, seed):
        super().__init__(range(original_size), num_replicas=num_replicas,
                         rank=rank, seed=seed)
        if pool_size < self.total_size:
            raise ValueError('CBGS pool is smaller than the distributed epoch budget')
        self.pool_size = pool_size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        positions = torch.randperm(self.pool_size, generator=generator)
        return iter(positions[self.rank:self.total_size:self.num_replicas].tolist())


def kd_weights(loss, epoch, max_epochs):
    """Use one-based training epochs, including both endpoints of the ramp."""
    start = loss.get('kd_decay_start_epoch')
    if start is None or epoch <= start:
        return loss.feature_weight, loss.response_weight
    factor = max(0, max_epochs - epoch) / (max_epochs - start)
    response = loss.response_weight * factor if loss.get('decay_response', False) else loss.response_weight
    return loss.feature_weight * factor, response


def _select_response_bbox_masks(scope, match_result):
    """Select the GT slots used by bbox response KD."""
    if scope == 'all_gt':
        return None
    if scope == 'matched_gt':
        if match_result is None:
            raise ValueError(
                'matched_gt bbox response KD requires a MatchResult')
        return match_result.matched_mask
    raise ValueError(f'Unsupported response bbox scope: {scope!r}')


def _linear_warmup_multistep_lambda(
        current_step, *, warmup_steps, warmup_ratio, steps_per_epoch,
        milestones, gamma):
    """Return a step-wise LR factor for linear warmup plus epoch milestones."""
    if warmup_steps and current_step < warmup_steps:
        alpha = current_step / warmup_steps
        return warmup_ratio * (1.0 - alpha) + alpha
    completed_milestones = sum(
        current_step >= milestone * steps_per_epoch
        for milestone in milestones
    )
    return gamma ** completed_milestones


class J4Experiment(BaseExperiment):
    """The shared J4 training loop with all experiment policies injected."""

    optimizer_param_group_policy = 'legacy_backbone'
    optimizer_betas = (0.9, 0.999)

    def __init__(self, *, config, model, matcher, scaler, mask_generator,
                 feature_loss_reducer,
                 backbone_conf, head_conf, ida_aug_conf, bda_aug_conf,
                 img_conf):
        self.config = config
        super().__init__(
            gpus=config.runtime.gpus,
            data_root=config.data.root,
            batch_size_per_device=config.runtime.batch_size_per_device,
            num_workers=config.data.num_workers,
            class_names=list(config.classes.names),
            backbone_conf=backbone_conf,
            head_conf=head_conf,
            ida_aug_conf=ida_aug_conf,
            bda_aug_conf=bda_aug_conf,
            default_root_dir=config.runtime.output_dir,
            use_train_val=config.data.split == 'trainval',
            build_model=False,
        )
        self.model = model
        self.img_conf = dict(img_conf)
        self.save_resolved_configs()
        self.proposal_target_layer = matcher
        self.change_gt = scaler
        self.generate_bev_mask = mask_generator
        self.feature_loss_reducer = feature_loss_reducer
        self.feature_mask_type = config.region.mask.type
        self.scaler_enabled = bool(config.region.scaler.enabled)
        self.key_idxes = list(config.data.key_idxes)
        self.data_use_cbgs = bool(config.data.use_cbgs)
        self.data_return_depth = True
        self.data_return_lidar = True
        self.train_info_paths = self._resolve_info_path(config.data.train_info)
        self.val_info_paths = self._resolve_info_path(config.data.val_info)
        self.loss_weights = {
            'detection': float(config.loss.detection_weight),
            'depth': float(config.loss.depth_weight),
            'feature': float(config.loss.feature_weight),
            'response': float(config.loss.response_weight),
        }
        self.response_bbox_scope = str(config.loss.response_bbox_scope)
        self.effective_learning_rate = float(
            config.derived.effective_learning_rate)
        self.optimizer_weight_decay = float(config.optimizer.weight_decay)
        self.backbone_lr_mult = float(config.optimizer.backbone_lr_mult)
        self.optimizer_param_group_policy = str(config.optimizer.param_group_policy)
        self.image_backbone_lr_mult = float(config.optimizer.image_backbone_lr_mult)
        self.image_backbone_weight_decay = float(
            config.optimizer.image_backbone_weight_decay)
        self.optimizer_betas = tuple(map(float, config.optimizer.betas))
        self.scheduler_type = str(config.scheduler.type)
        self.scheduler_milestones = list(config.scheduler.milestones)
        self.scheduler_warmup_steps = int(config.scheduler.warmup_steps)
        self.scheduler_warmup_ratio = float(config.scheduler.warmup_ratio)
        self.scheduler_gamma = float(config.scheduler.gamma)
        self.scheduler_min_lr_ratio = float(config.scheduler.min_lr_ratio)
        self.resolved_config = OmegaConf.to_container(config, resolve=True)
        self.hparams.update({'resolved_config': self.resolved_config})

    def _resolve_info_path(self, value):
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = Path(self.data_root) / path
        return str(path)

    def on_save_checkpoint(self, checkpoint):
        checkpoint['labeldistill_schema_version'] = self.config.schema_version
        checkpoint['labeldistill_resolved_config'] = self.resolved_config

    def on_load_checkpoint(self, checkpoint):
        """Remove the legacy experiment's provably duplicated teacher keys.

        Older J4 LightningModules registered the same frozen CenterPoint both
        below ``model.centerpoint`` and again as top-level ``centerpoint``.
        Refuse any ambiguous conversion: a legacy key is dropped only when its
        model-prefixed peer exists and is byte-for-byte tensor equivalent.
        """
        state_dict = checkpoint.get('state_dict', {})
        legacy_keys = [
            key for key in state_dict if key.startswith('centerpoint.')
        ]
        for legacy_key in legacy_keys:
            model_key = f'model.{legacy_key}'
            if model_key not in state_dict:
                raise RuntimeError(
                    'Legacy checkpoint contains an unpaired teacher key: '
                    f'{legacy_key}')
            legacy_value = state_dict[legacy_key]
            model_value = state_dict[model_key]
            if (
                legacy_value.shape != model_value.shape
                or legacy_value.dtype != model_value.dtype
                or not torch.equal(legacy_value, model_value)
            ):
                raise RuntimeError(
                    'Legacy checkpoint contains conflicting duplicated '
                    f'teacher weights: {legacy_key} vs {model_key}')
        for legacy_key in legacy_keys:
            state_dict.pop(legacy_key)

    @staticmethod
    def _call_target(model):
        return model.module if isinstance(
            model, torch.nn.parallel.DistributedDataParallel) else model

    def training_step(self, batch, batch_idx=None):
        (sweep_imgs, mats, _, _, gt_boxes, gt_labels,
         lidar_pts, depth_labels) = batch
        target_model = self._call_target(self.model)
        bev_mask, bev_box, bev_label, targets = target_model.get_targets(
            gt_boxes, gt_labels)
        outputs = self.model(
            bev_mask, bev_box, bev_label, sweep_imgs, mats, lidar_pts)
        student = outputs.student
        teacher = outputs.teacher

        match_result = None
        bev_roi_mask = None
        if self.feature_loss_reducer is not None:
            match_result = self.proposal_target_layer(
                teacher.proposals, gt_boxes, gt_labels,
                bda_mats=mats.get('bda_mat'))
            if self.scaler_enabled:
                match_result = self.change_gt.forward(match_result)
        elif self.feature_mask_type == 'gt_heatmap':
            bev_roi_mask = self.build_gt_heatmap_mask(targets[0])
        else:
            match_result = self.proposal_target_layer(
                teacher.proposals, gt_boxes, gt_labels)
            if self.scaler_enabled:
                match_result = self.change_gt.forward(match_result)
            bev_roi_mask = self.generate_bev_mask(match_result, len(gt_boxes))

        detection_loss, response_loss = target_model.response_loss(
            targets,
            student.raw_preds,
            teacher.raw_preds,
            gt_labels=gt_labels,
            response_valid_masks=_select_response_bbox_masks(
                self.response_bbox_scope, match_result),
        )
        if len(depth_labels.shape) == 5:
            depth_labels = depth_labels[:, 0, ...]
        depth_labels = depth_labels.to(student.depth.device)
        depth_loss = self.get_depth_loss(depth_labels, student.depth)
        feature_output = None
        if self.feature_loss_reducer is not None:
            feature_output = self.feature_loss_reducer(
                teacher.backbone_features,
                student.distill_features,
                match_result,
            )
            feature_loss = feature_output.loss
        else:
            feature_loss = self.get_feature_distill_loss(
                teacher.backbone_features,
                student.distill_features,
                bev_roi_mask,
            )

        weighted_detection = detection_loss * self.loss_weights['detection']
        weighted_depth = depth_loss * self.loss_weights['depth']
        feature_weight, response_weight = kd_weights(
            self.config.loss, self.current_epoch + 1, self.config.runtime.max_epochs)
        weighted_feature = feature_loss * feature_weight
        weighted_response = response_loss * response_weight
        if self.config.loss.get('kd_decay_start_epoch') is not None and batch_idx == 0:
            self.log('train/feature_weight', feature_weight, on_step=True, on_epoch=False)
            self.log('train/response_weight', response_weight, on_step=True, on_epoch=False)
        total_loss = (
            weighted_detection + weighted_depth
            + weighted_feature + weighted_response)
        if not torch.isfinite(total_loss):
            raise FloatingPointError(
                f'Non-finite total loss at global_step={self.global_step}: '
                f'detection={weighted_detection.detach().float().item():.6g}, '
                f'response={weighted_response.detach().float().item():.6g}, '
                f'depth={weighted_depth.detach().float().item():.6g}, '
                f'distill={weighted_feature.detach().float().item():.6g}')

        self.log('train/total_loss', total_loss, on_step=True, prog_bar=True,
                 sync_dist=True)
        self.log('train/detection_loss', weighted_detection, on_step=True,
                 prog_bar=True, sync_dist=True)
        self.log('train/response_loss', weighted_response, on_step=True,
                 sync_dist=True)
        self.log('train/depth_loss', weighted_depth, on_step=True,
                 sync_dist=True)
        self.log('train/distill_loss', weighted_feature, on_step=True,
                 sync_dist=True)
        if feature_output is not None:
            effective = feature_output.effective_gt_count
            matched = feature_output.matched_gt_count
            value_sum = feature_output.teacher_value_sum
            skipped = feature_output.skipped_gt_count
            self.log(
                'train/feature_effective_gt', effective,
                on_step=True, sync_dist=True)
            self.log(
                'train/feature_matched_rate',
                matched / effective.clamp_min(1.0),
                on_step=True, sync_dist=True)
            self.log(
                'train/feature_teacher_value_mean',
                value_sum / effective.clamp_min(1.0),
                on_step=True, sync_dist=True)
            self.log(
                'train/feature_teacher_value_sum', value_sum,
                on_step=True, sync_dist=True)
            self.log(
                'train/feature_skipped_gt', skipped,
                on_step=True, sync_dist=True)
            for level_idx, level_loss in enumerate(
                    feature_output.level_losses):
                self.log(
                    f'train/feature_level{level_idx}_raw', level_loss,
                    on_step=True, sync_dist=True)
            for group_name, group_loss in feature_output.group_losses.items():
                self.log(
                    f'train/feature_{group_name}_raw', group_loss,
                    on_step=True, sync_dist=True)
        if self.config.diagnostics.enabled:
            self._diagnostics_batch = ({
                'raw/detection': detection_loss.detach(),
                'raw/depth': depth_loss.detach(),
                'raw/feature': feature_loss.detach(),
                'raw/response': response_loss.detach(),
                'weighted/detection': weighted_detection.detach(),
                'weighted/depth': weighted_depth.detach(),
                'weighted/feature': weighted_feature.detach(),
                'weighted/response': weighted_response.detach(),
                'total': total_loss.detach(),
            }, int(sweep_imgs.shape[0]))
        return total_loss

    @staticmethod
    def build_gt_heatmap_mask(task_heatmaps):
        """Merge CenterPoint task heatmaps into the legacy GT-guided mask."""
        if not task_heatmaps:
            raise ValueError('GT heatmap mask requires at least one task heatmap')
        return torch.cat(task_heatmaps, dim=1).sum(dim=1, keepdim=True)

    @staticmethod
    def get_feature_distill_loss(lidar_feat, distill_feats, bev_mask=None,
                                 binary_mask=False):
        if len(lidar_feat) != len(distill_feats):
            raise ValueError(
                f'Feature level mismatch: teacher={len(lidar_feat)}, '
                f'student={len(distill_feats)}')
        losses = distill_feats[0].new_zeros((), dtype=torch.float32)
        if bev_mask is not None:
            bev_mask = [
                F.interpolate(bev_mask.float(), size=feat.shape[-2:],
                              mode='bilinear', align_corners=False)
                for feat in lidar_feat
            ]
            if binary_mask:
                bev_mask = [(mask > 0).float() for mask in bev_mask]

        for teacher_feature, student_feature, level_mask in zip(
                lidar_feat, distill_feats,
                bev_mask if bev_mask is not None else [None] * len(lidar_feat)):
            if teacher_feature.shape != student_feature.shape:
                raise ValueError(
                    'Feature shape mismatch: '
                    f'teacher={tuple(teacher_feature.shape)}, '
                    f'student={tuple(student_feature.shape)}')
            level_loss = (
                teacher_feature.detach().float() - student_feature.float()
            ).square().mean(dim=1)
            if level_mask is None:
                losses += level_loss.mean()
            else:
                spatial_mask = level_mask[:, 0]
                losses += (
                    (level_loss * spatial_mask).sum()
                    / spatial_mask.sum().clamp_min(1.0))
        return losses

    def eval_step(self, batch, batch_idx, prefix: str):
        sweep_imgs, mats, _, img_metas, _, _ = batch
        preds = self.model(x=sweep_imgs, mats_dict=mats)
        results = self._call_target(self.model).get_bboxes(preds, img_metas)
        for result, meta in zip(results, img_metas):
            result[0] = result[0].detach().cpu().numpy()
            result[1] = result[1].detach().cpu().numpy()
            result[2] = result[2].detach().cpu().numpy()
            result.append(meta)
        return results

    def on_test_epoch_end(self):
        if self.config.evaluation.run_metrics:
            return super().on_test_epoch_end()
        outputs = getattr(self, '_test_step_outputs', [])
        rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_available()
            and torch.distributed.is_initialized()
            else 0
        )
        output_path = (
            Path(self.config.runtime.output_dir)
            / f'predictions_rank_{rank}.pt'
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(outputs, output_path)
        self._test_step_outputs = []

    def train_dataloader(self):
        info_paths = (
            [self.train_info_paths, self.val_info_paths]
            if self.use_train_val else self.train_info_paths)
        match_budget = self.config.data.get('cbgs_match_original_length', False)
        dataset = NuscDetDataset(
            ida_aug_conf=self.ida_aug_conf,
            bda_aug_conf=self.bda_aug_conf,
            classes=self.class_names,
            data_root=self.data_root,
            info_paths=info_paths,
            is_train=True,
            use_cbgs=self.data_use_cbgs,
            cbgs_seed=self.config.experiment.seed if match_budget else None,
            img_conf=self.img_conf,
            num_sweeps=self.num_sweeps,
            sweep_idxes=self.sweep_idxes,
            key_idxes=self.key_idxes,
            return_depth=True,
            return_lidar=True,
            use_fusion=self.use_fusion,
            history_fallback=self.config.data.train_history_fallback,
        )
        sampler = None
        if match_budget:
            # EMA inspects this loader before Lightning attaches a trainer.
            dist = torch.distributed
            replicas = dist.get_world_size() if dist.is_initialized() else 1
            rank = dist.get_rank() if dist.is_initialized() else 0
            sampler = BudgetCBGSSampler(
                len(dataset.infos), len(dataset), replicas, rank, self.config.experiment.seed)
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size_per_device,
            num_workers=self.num_workers,
            drop_last=True,
            shuffle=False,
            collate_fn=partial(
                collate_fn, is_return_depth=True, is_return_lidar=True),
            sampler=sampler,
        )

    def configure_optimizers(self):
        if self.optimizer_param_group_policy == 'convnext_image':
            groups = ImageOptimizerGroups.build(
                self.model,
                lr=self.effective_learning_rate,
                image_lr_mult=self.image_backbone_lr_mult,
                weight_decay=self.optimizer_weight_decay,
                image_weight_decay=self.image_backbone_weight_decay,
            )
            self.optimizer_group_summary = ImageOptimizerGroups.summarize(groups)
            print(f'Optimizer parameter groups: {self.optimizer_group_summary}')
            optimizer = torch.optim.AdamW(
                groups, lr=self.effective_learning_rate,
                weight_decay=self.optimizer_weight_decay, betas=self.optimizer_betas,
            )
        elif self.optimizer_param_group_policy == 'legacy_backbone':
            wrapper_config = dict(
                type='OptimWrapper',
                optimizer=dict(
                    type='AdamW',
                    lr=self.effective_learning_rate,
                    weight_decay=self.optimizer_weight_decay,
                    betas=self.optimizer_betas,
                ),
                paramwise_cfg=dict(custom_keys={
                    'backbone': dict(lr_mult=self.backbone_lr_mult),
                }),
            )
            optimizer = build_optim_wrapper(self.model, wrapper_config)
            if hasattr(optimizer, 'optimizer'):
                optimizer = optimizer.optimizer
        else:
            raise ValueError(
                f'Unsupported optimizer grouping: {self.optimizer_param_group_policy!r}')
        if self.scheduler_type == 'MultiStepLR':
            if self.scheduler_warmup_steps > 0:
                total_steps = int(self.trainer.estimated_stepping_batches)
                steps_per_epoch = max(
                    1, math.ceil(total_steps / self.config.runtime.max_epochs))
                scheduler = LambdaLR(
                    optimizer,
                    lambda step: _linear_warmup_multistep_lambda(
                        step,
                        warmup_steps=self.scheduler_warmup_steps,
                        warmup_ratio=self.scheduler_warmup_ratio,
                        steps_per_epoch=steps_per_epoch,
                        milestones=self.scheduler_milestones,
                        gamma=self.scheduler_gamma,
                    ),
                )
                return {
                    'optimizer': optimizer,
                    'lr_scheduler': {
                        'scheduler': scheduler,
                        'interval': 'step',
                        'frequency': 1,
                    },
                }
            scheduler = MultiStepLR(
                optimizer,
                self.scheduler_milestones,
                gamma=self.scheduler_gamma,
            )
            return [[optimizer], [scheduler]]

        if self.scheduler_type != 'LinearWarmupCosine':
            raise ValueError(f'Unsupported scheduler: {self.scheduler_type!r}')
        total_steps = int(self.trainer.estimated_stepping_batches)
        warmup_steps = self.scheduler_warmup_steps
        warmup_ratio = self.scheduler_warmup_ratio
        min_lr_ratio = self.scheduler_min_lr_ratio

        def lr_lambda(current_step):
            if warmup_steps and current_step < warmup_steps:
                alpha = current_step / warmup_steps
                return warmup_ratio * (1.0 - alpha) + alpha
            progress = (
                (current_step - warmup_steps)
                / max(1, total_steps - warmup_steps)
            )
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        scheduler = LambdaLR(optimizer, lr_lambda)
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step',
                'frequency': 1,
            },
        }
