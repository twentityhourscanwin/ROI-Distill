"""Cross-field validation and deterministic derived values."""

import hashlib
import math
import re
from pathlib import Path
from typing import List

from omegaconf import DictConfig, OmegaConf


class ConfigValidationError(ValueError):
    """Raised when an experiment config is unsafe or internally inconsistent."""


def _require(condition: bool, message: str, errors: List[str]) -> None:
    if not condition:
        errors.append(message)


def _resolve_path(path: str, project_root: Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = project_root / candidate
    return candidate.resolve()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_experiment_name(config: DictConfig, errors: List[str]) -> None:
    name = config.experiment.name
    match = re.fullmatch(r"j[1-5]_wl(\d+)_wh(\d+)", name)
    if match is None:
        return
    # Historical names encode 0.5 as ``05`` and 0.35 as ``035``.
    expected_low = int(match.group(1)) / (10 ** (len(match.group(1)) - 1))
    expected_high = int(match.group(2)) / (10 ** (len(match.group(2)) - 1))
    _require(
        math.isclose(expected_low, config.region.mask.w_low),
        f"experiment.name encodes w_low={expected_low}, but config has "
        f"{config.region.mask.w_low}",
        errors,
    )
    _require(
        math.isclose(expected_high, config.region.mask.w_high),
        f"experiment.name encodes w_high={expected_high}, but config has "
        f"{config.region.mask.w_high}",
        errors,
    )


def validate_config(
    config: DictConfig,
    project_root: Path,
    *,
    require_checkpoint: bool = True,
) -> DictConfig:
    """Validate in place, populate ``derived``, and return ``config``.

    Validation is intentionally strict: an invalid experiment must fail before
    model construction or any trainer side effects.
    """
    project_root = Path(project_root).resolve()
    errors: List[str] = []

    _require(config.schema_version == 1, "schema_version must be 1", errors)
    _require(config.runtime.gpus > 0, "runtime.gpus must be positive", errors)
    _require(
        config.runtime.num_nodes > 0, "runtime.num_nodes must be positive", errors
    )
    _require(
        config.runtime.batch_size_per_device > 0,
        "runtime.batch_size_per_device must be positive",
        errors,
    )
    _require(
        config.runtime.accumulate_grad_batches > 0,
        "runtime.accumulate_grad_batches must be positive",
        errors,
    )
    if config.runtime.limit_train_batches is not None:
        _require(
            config.runtime.limit_train_batches > 0,
            "runtime.limit_train_batches must be positive when set",
            errors,
        )
    if config.runtime.limit_test_batches is not None:
        _require(
            config.runtime.limit_test_batches > 0,
            "runtime.limit_test_batches must be positive when set",
            errors,
        )
    _require(config.runtime.max_epochs > 0, "runtime.max_epochs must be positive", errors)
    _require(
        config.runtime.gradient_clip_val >= 0,
        "runtime.gradient_clip_val must be non-negative",
        errors,
    )
    if config.runtime.run_id is not None:
        _require(
            re.fullmatch(r"\d{8}_\d{6}", config.runtime.run_id) is not None,
            "runtime.run_id must use YYYYMMDD_HHMMSS",
            errors,
        )
    _require(config.checkpoint.save_top_k >= -1, "checkpoint.save_top_k must be >= -1", errors)
    _require(
        Path(config.checkpoint.root_dir).expanduser().is_absolute(),
        "checkpoint.root_dir must be an absolute path",
        errors,
    )
    _require(
        config.checkpoint.every_n_epochs > 0,
        "checkpoint.every_n_epochs must be positive",
        errors,
    )
    for field in ("log_every_n_steps", "gradient_every_n_steps", "update_every_n_steps"):
        _require(
            config.diagnostics[field] > 0,
            f"diagnostics.{field} must be positive", errors,
        )
    milestones = list(config.checkpoint.milestone_epochs)
    _require(
        all(epoch > 0 for epoch in milestones)
        and milestones == sorted(set(milestones)),
        "checkpoint.milestone_epochs must be sorted unique positive epochs", errors,
    )
    if milestones:
        _require(
            config.checkpoint.save_top_k != 0,
            "milestone retention requires checkpoint.save_top_k != 0", errors,
        )
        _require(
            all(epoch % config.checkpoint.every_n_epochs == 0 for epoch in milestones)
            if config.checkpoint.every_n_epochs > 0 else False,
            "milestone epochs must align with checkpoint.every_n_epochs", errors,
        )
    _require(config.data.num_workers >= 0, "data.num_workers must be non-negative", errors)
    _require(
        config.data.split in {"train", "trainval"},
        "data.split must be 'train' or 'trainval'",
        errors,
    )

    pure_student = config.student.training_mode == "pure_student"
    if config.data.cbgs_match_original_length:
        _require(config.data.use_cbgs and not pure_student,
                 "cbgs_match_original_length requires CBGS and distillation", errors)
    start = config.loss.kd_decay_start_epoch
    if start is not None:
        _require(not pure_student and 1 <= start < config.runtime.max_epochs,
                 "kd_decay_start_epoch must be a distillation epoch before the last", errors)
    _require(not config.loss.decay_response or start is not None,
             "decay_response requires kd_decay_start_epoch", errors)
    if pure_student:
        _require(config.loss.feature_weight == 0 and config.loss.response_weight == 0,
                 "pure_student requires both KD weights to be zero", errors)
    supported_values = {
        "student.training_mode": (config.student.training_mode, {"distillation", "pure_student"}),
        "data.train_history_fallback": (
            config.data.train_history_fallback, {"previous_valid", "current"},
        ),
        "data.dataset": (config.data.dataset, {"nuscenes"}),
        "data.preprocessing_version": (config.data.preprocessing_version, {1, 2}),
        "student.type": (
            config.student.type,
            {"camera_bevdepth_r50", "camera_bevdepth_r101",
             "camera_bevdepth_convnextb"},
        ),
        "student.temporal_kd_selection": (
            config.student.temporal_kd_selection,
            {"full", "legacy_half", "current_t2_half_t6"},
        ),
        "teacher.type": (config.teacher.type, {"frozen_centerpoint"}),
        "teacher.proposal.nms_type": (config.teacher.proposal.nms_type, {"circle"}),
        "matching.type": (
            config.matching.type,
            {"center_distance", "scale_conditioned_center_distance"},
        ),
        "matching.class_policy": (
            config.matching.class_policy,
            {"same_task_group", "exact_class"},
        ),
        "matching.selection": (
            config.matching.selection,
            {"highest_score", "score_first_nearest_unmatched_gt"},
        ),
        "region.scaler.type": (
            config.region.scaler.type,
            {"adaptive_gt_scaler_v3", "proposal_center_only"},
        ),
        "region.value.type": (
            config.region.value.type,
            {"legacy_discrete", "normalized_squared_margin", "uniform_gt"},
        ),
        "region.mask.type": (
            config.region.mask.type,
            {
                "gt_heatmap",
                "quality_aware_mask_v3",
                "per_gt_gaussian",
                "per_gt_elliptical_gaussian",
            },
        ),
        "region.mask.overlap_merge": (
            config.region.mask.overlap_merge,
            {"max", "sum"},
        ),
        "loss.response_bbox_scope": (
            config.loss.response_bbox_scope,
            {"all_gt", "matched_gt"},
        ),
        "optimizer.type": (config.optimizer.type, {"AdamW"}),
        "scheduler.type": (
            config.scheduler.type,
            {"MultiStepLR", "LinearWarmupCosine"},
        ),
        "runtime.precision": (
            str(config.runtime.precision),
            {"16", "16-mixed", "bf16", "bf16-mixed", "32", "64"},
        ),
        "runtime.distributed_backend": (
            config.runtime.distributed_backend,
            {"nccl", "gloo", "mpi", "ucc"},
        ),
    }
    for path, (value, supported) in supported_values.items():
        _require(value in supported, f"{path}={value!r} is not supported", errors)
    if config.region.scaler.enabled and config.region.scaler.type == "proposal_center_only":
        _require(
            config.matching.type == "scale_conditioned_center_distance"
            and config.region.value.type == "normalized_squared_margin"
            and config.region.mask.type == "per_gt_gaussian",
            "proposal_center_only requires B1 matching/value and per_gt_gaussian",
            errors,
        )
    _require(
        config.optimizer.param_group_policy in {"legacy_backbone", "convnext_image"},
        "optimizer.param_group_policy is not supported",
        errors,
    )
    if config.optimizer.param_group_policy == "convnext_image":
        _require(
            config.student.type == "camera_bevdepth_convnextb",
            "convnext_image requires a ConvNeXt-B student",
            errors,
        )
    _require(
        config.optimizer.image_backbone_lr_mult > 0,
        "optimizer.image_backbone_lr_mult must be positive", errors,
    )
    _require(
        config.optimizer.image_backbone_weight_decay >= 0,
        "optimizer.image_backbone_weight_decay must be non-negative", errors,
    )
    _require(
        len(config.optimizer.betas) == 2
        and all(0 <= value < 1 for value in config.optimizer.betas),
        "optimizer.betas must contain two values in [0, 1)", errors,
    )
    _require(
        config.student.image.pretrained_weights == "IMAGENET1K_V1",
        "student.image.pretrained_weights must be IMAGENET1K_V1", errors,
    )
    w_low = config.region.mask.w_low
    w_high = config.region.mask.w_high
    if config.region.mask.type == "quality_aware_mask_v3":
        _require(
            w_low is not None
            and w_high is not None
            and 0 < w_low <= w_high < 1,
            "need 0 < w_low <= w_high < 1",
            errors,
        )
    _require(config.region.scaler.mu >= 0, "region.scaler.mu must be non-negative", errors)
    _require(
        config.region.scaler.velocity_scale >= 0,
        "region.scaler.velocity_scale must be non-negative",
        errors,
    )
    _require(
        config.region.mask.max_distance > 0,
        "region.mask.max_distance must be positive",
        errors,
    )
    _require(
        0 < config.region.mask.gaussian_overlap <= 1,
        "region.mask.gaussian_overlap must be in (0, 1]",
        errors,
    )
    _require(
        config.region.mask.min_radius >= 0,
        "region.mask.min_radius must be non-negative",
        errors,
    )
    _require(
        config.region.scaler.max_distance > 0,
        "region.scaler.max_distance must be positive",
        errors,
    )

    class_names = list(config.classes.names)
    flattened_tasks = [name for task in config.classes.tasks for name in task]
    _require(len(class_names) == 10, "classes.names must contain 10 classes", errors)
    _require(
        len(flattened_tasks) == len(set(flattened_tasks)),
        "classes.tasks contains duplicate classes",
        errors,
    )
    _require(
        set(flattened_tasks) == set(class_names),
        "classes.tasks must cover exactly classes.names",
        errors,
    )
    _require(
        len(config.teacher.proposal.min_radius) == len(config.classes.tasks),
        "teacher proposal min_radius count must equal task count",
        errors,
    )
    _require(
        0 <= config.teacher.proposal.score_threshold < 1,
        "teacher.proposal.score_threshold must be in [0, 1)",
        errors,
    )
    _require(config.teacher.proposal.max_num > 0, "teacher.proposal.max_num must be positive", errors)
    _require(
        config.teacher.proposal.post_max_size > 0,
        "teacher.proposal.post_max_size must be positive",
        errors,
    )
    _require(
        len(config.teacher.proposal.post_center_range) == 6,
        "teacher.proposal.post_center_range must have 6 values",
        errors,
    )
    if config.matching.type == "center_distance":
        _require(
            config.matching.class_policy == "same_task_group",
            "center_distance requires matching.class_policy=same_task_group",
            errors,
        )
        _require(
            config.matching.selection == "highest_score",
            "center_distance requires matching.selection=highest_score",
            errors,
        )
        _require(
            not config.matching.one_to_one,
            "matching.one_to_one=true is not implemented for legacy "
            "center_distance",
            errors,
        )
        _require(
            set(config.matching.distance_thresholds.keys()) == set(class_names),
            "matching.distance_thresholds must cover every class exactly once",
            errors,
        )
        for class_name, thresholds in config.matching.distance_thresholds.items():
            _require(
                0 < thresholds.high <= thresholds.medium,
                f"matching thresholds for {class_name} need 0 < high <= medium",
                errors,
            )
    elif config.matching.type == "scale_conditioned_center_distance":
        small_classes = list(config.matching.small_classes)
        large_classes = list(config.matching.large_classes)
        grouped_classes = small_classes + large_classes
        _require(
            config.matching.class_policy == "exact_class",
            "scale-conditioned matching requires class_policy=exact_class",
            errors,
        )
        _require(
            config.matching.selection == "score_first_nearest_unmatched_gt",
            "scale-conditioned matching requires "
            "selection=score_first_nearest_unmatched_gt",
            errors,
        )
        _require(
            config.matching.one_to_one,
            "scale-conditioned matching requires one_to_one=true",
            errors,
        )
        _require(
            config.matching.strict_less_than,
            "scale-conditioned matching requires strict_less_than=true",
            errors,
        )
        _require(
            len(grouped_classes) == len(set(grouped_classes))
            and set(grouped_classes) == set(class_names),
            "matching small/large classes must partition classes.names",
            errors,
        )
        _require(
            config.matching.trust_radius.small is not None
            and config.matching.trust_radius.small > 0,
            "matching.trust_radius.small must be positive",
            errors,
        )
        _require(
            config.matching.trust_radius.large is not None
            and config.matching.trust_radius.large > 0,
            "matching.trust_radius.large must be positive",
            errors,
        )
        _require(
            set(config.matching.official_class_ranges.keys()) == set(class_names)
            and all(
                value > 0
                for value in config.matching.official_class_ranges.values()
            ),
            "matching.official_class_ranges must contain every class with a "
            "positive range",
            errors,
        )
        if config.region.value.type == "normalized_squared_margin":
            _require(
                not config.region.value.use_teacher_score
                and math.isclose(config.region.value.unmatched_value, 0.0),
                "teacher-value experiments require use_teacher_score=false "
                "and unmatched_value=0",
                errors,
            )
            _require(
                config.loss.response_bbox_scope == "matched_gt",
                "teacher-value experiments require "
                "loss.response_bbox_scope=matched_gt",
                errors,
            )
        elif config.region.value.type == "uniform_gt":
            _require(
                not config.region.value.use_teacher_score
                and math.isclose(config.region.value.unmatched_value, 1.0),
                "uniform-GT experiments require use_teacher_score=false "
                "and unmatched_value=1",
                errors,
            )
            _require(
                not config.region.scaler.enabled,
                "uniform-GT B0 requires region.scaler.enabled=false",
                errors,
            )
            _require(
                config.loss.response_bbox_scope == "all_gt",
                "uniform-GT B0 requires loss.response_bbox_scope=all_gt",
                errors,
            )
        else:
            _require(
                False,
                "scale-conditioned matching requires normalized_squared_margin "
                "or uniform_gt value policy",
                errors,
            )
        _require(
            config.region.mask.type in {
                "per_gt_gaussian", "per_gt_elliptical_gaussian"
            }
            and not config.region.mask.normalize_per_instance
            and config.region.mask.overlap_merge == "max",
            "center-value baseline requires raw per-GT Gaussian masks "
            "with max overlap",
            errors,
        )

    _require(
        len(config.distillation.feature_channels) > 0,
        "distillation needs at least one feature level",
        errors,
    )
    _require(
        list(config.distillation.feature_channels) == [128, 256],
        "camera BEVDepth/frozen_centerpoint requires "
        "distillation.feature_channels=[128, 256]",
        errors,
    )
    _require(
        all(channel > 0 for channel in config.distillation.feature_channels),
        "distillation.feature_channels must be positive",
        errors,
    )
    _require(config.student.output_channels > 0, "student.output_channels must be positive", errors)
    source_size = list(config.student.image.source_size)
    final_size = list(config.student.image.final_size)
    augmentation = config.data.augmentation
    for name in ("image_rotation", "bev_rotation", "bev_scale"):
        limits = list(augmentation[name])
        valid = (
            len(limits) == 2
            and all(math.isfinite(value) for value in limits)
            and limits[0] <= limits[1]
        )
        if name == "bev_scale":
            valid = valid and limits[0] > 0
        _require(
            valid,
            f"data.augmentation.{name} must contain finite ordered bounds"
            + (" with a positive minimum" if name == "bev_scale" else ""),
            errors,
        )
    for name in ("bev_flip_x", "bev_flip_y"):
        probability = augmentation[name]
        _require(
            math.isfinite(probability) and 0 <= probability <= 1,
            f"data.augmentation.{name} must be finite and in [0, 1]",
            errors,
        )

    resize_limit = list(config.student.image.resize_limit)
    _require(
        len(source_size) == 2 and all(value > 0 for value in source_size),
        "student.image.source_size must contain two positive values",
        errors,
    )
    _require(
        len(final_size) == 2 and all(value > 0 for value in final_size),
        "student.image.final_size must contain two positive values",
        errors,
    )
    _require(
        len(resize_limit) == 2
        and all(math.isfinite(value) for value in resize_limit)
        and 0 < resize_limit[0] <= resize_limit[1],
        "student.image.resize_limit must contain 0 < min <= max",
        errors,
    )
    _require(
        0 <= config.student.image.drop_path_rate < 1,
        "student.image.drop_path_rate must be in [0, 1)",
        errors,
    )
    if config.student.type in {
        "camera_bevdepth_r50", "camera_bevdepth_r101",
    } and len(final_size) == 2:
        _require(
            all(value % 32 == 0 for value in final_size),
            "ResNet student.image.final_size must be divisible by 32 "
            "for the four-stage image neck",
            errors,
        )
    if config.student.type == "camera_bevdepth_convnextb" and len(final_size) == 2:
        _require(
            all(value % 32 == 0 for value in final_size),
            "ConvNeXt-B student.image.final_size must be divisible by 32",
            errors,
        )
    if config.student.temporal_kd_selection != "full":
        _require(
            config.student.output_channels % 2 == 0,
            "student.output_channels must be even for temporal KD selection",
            errors,
        )
    if config.student.temporal_kd_selection == "current_t2_half_t6":
        _require(
            len(config.data.key_idxes) == 4,
            "current_t2_half_t6 requires exactly five frames",
            errors,
        )

    if config.scheduler.type == "MultiStepLR":
        milestones = list(config.scheduler.milestones)
        _require(
            bool(milestones)
            and all(value > 0 for value in milestones)
            and milestones == sorted(milestones),
            "MultiStepLR milestones must be a non-empty sorted positive list",
            errors,
        )
        _require(
            0 < config.scheduler.gamma <= 1,
            "scheduler.gamma must be in (0, 1]",
            errors,
        )
    elif config.scheduler.type == "LinearWarmupCosine":
        _require(
            0 <= config.scheduler.min_lr_ratio <= 1,
            "scheduler.min_lr_ratio must be in [0, 1]",
            errors,
        )

    _require(
        config.scheduler.warmup_steps >= 0,
        "scheduler.warmup_steps must be non-negative",
        errors,
    )
    _require(
        0 < config.scheduler.warmup_ratio <= 1,
        "scheduler.warmup_ratio must be in (0, 1]",
        errors,
    )

    point_range = list(config.geometry.point_cloud_range)
    voxel_size = list(config.geometry.lidar_voxel_size)
    _require(len(point_range) == 6, "geometry.point_cloud_range must have 6 values", errors)
    _require(len(voxel_size) == 3, "geometry.lidar_voxel_size must have 3 values", errors)
    _require(
        config.geometry.bev_output_stride > 0,
        "geometry.bev_output_stride must be positive",
        errors,
    )
    if (
        len(point_range) == 6
        and len(voxel_size) == 3
        and all(value > 0 for value in voxel_size)
        and config.geometry.bev_output_stride > 0
    ):
        extents = [point_range[3] - point_range[0], point_range[4] - point_range[1]]
        _require(all(extent > 0 for extent in extents), "BEV extents must be positive", errors)
        _require(all(value > 0 for value in voxel_size), "voxel sizes must be positive", errors)
        cell_size = [
            voxel_size[0] * config.geometry.bev_output_stride,
            voxel_size[1] * config.geometry.bev_output_stride,
        ]
        feature_map_float = (
            [extent / cell for extent, cell in zip(extents, cell_size)]
            if all(extent > 0 for extent in extents)
            else []
        )
        _require(
            bool(feature_map_float)
            and all(math.isclose(value, round(value)) for value in feature_map_float),
            "BEV range must divide evenly by voxel size × stride",
            errors,
        )
        feature_map_size = [int(round(value)) for value in feature_map_float]
    else:
        cell_size = []
        feature_map_size = []

    _validate_experiment_name(config, errors)

    checkpoint_path = _resolve_path(config.teacher.checkpoint, project_root)
    if require_checkpoint and not pure_student:
        _require(
            checkpoint_path.is_file(),
            f"teacher checkpoint does not exist: {checkpoint_path}",
            errors,
        )

    if errors:
        formatted = "\n".join(f"  - {message}" for message in errors)
        raise ConfigValidationError(f"Invalid LabelDistill config:\n{formatted}")

    global_batch_size = (
        config.runtime.gpus
        * config.runtime.num_nodes
        * config.runtime.batch_size_per_device
        * config.runtime.accumulate_grad_batches
    )
    config.derived.global_batch_size = global_batch_size
    config.derived.effective_learning_rate = (
        config.optimizer.base_lr_at_global_batch_64 * global_batch_size / 64
    )
    config.derived.key_frame_count = len(config.data.key_idxes) + 1
    config.derived.feature_map_size = feature_map_size
    config.derived.bev_cell_size = cell_size
    config.derived.student_bev_input_channels = (
        config.student.output_channels * config.derived.key_frame_count
    )
    config.derived.teacher_checkpoint_sha256 = (
        "not_used" if pure_student else sha256_file(checkpoint_path)
        if pure_student or (require_checkpoint and checkpoint_path.is_file())
        else "unavailable"
    )

    # Resolve all interpolations and mandatory values before returning.
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    OmegaConf.set_readonly(config, True)
    return config
