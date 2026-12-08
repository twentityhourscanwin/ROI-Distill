"""Build PyTorch Lightning runtime objects from resolved config."""

from datetime import timedelta
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy

from labeldistill.callbacks.ema import EMACallback
from labeldistill.callbacks.milestone_checkpoint import MilestoneCheckpoint
from labeldistill.callbacks.training_diagnostics import TrainingDiagnostics
from labeldistill.config.run import checkpoint_directory


def build_trainer(config, experiment, *, for_evaluation=False):
    precision_map = {
        '16': '16-mixed',
        '16-mixed': '16-mixed',
        'bf16': 'bf16-mixed',
        'bf16-mixed': 'bf16-mixed',
        '32': 32,
        '64': 64,
    }
    checkpoint_dir = checkpoint_directory(config)
    checkpoint_class = (
        MilestoneCheckpoint if config.checkpoint.milestone_epochs else ModelCheckpoint
    )
    checkpoint_options = (
        {"milestones": list(config.checkpoint.milestone_epochs)}
        if config.checkpoint.milestone_epochs else {}
    )
    checkpoint_callback = checkpoint_class(
        **checkpoint_options,
        dirpath=str(checkpoint_dir),
        filename='epoch_{epoch:02d}',
        save_top_k=config.checkpoint.save_top_k,
        save_last='link' if config.checkpoint.save_last else False,
        enable_version_counter=False,
        monitor='epoch',
        mode='max',
        every_n_epochs=config.checkpoint.every_n_epochs,
        save_on_train_epoch_end=True,
        auto_insert_metric_name=False,
    )
    callbacks = [] if for_evaluation else [checkpoint_callback]
    if config.diagnostics.enabled and not for_evaluation:
        callbacks.insert(0, TrainingDiagnostics(
            config.diagnostics, output_dir=config.runtime.output_dir,
        ))
    if config.ema.enabled and not for_evaluation:
        # Preserve the legacy callback's update-count convention until EMA is
        # independently migrated and numerically frozen.
        dataset = experiment.train_dataloader().dataset
        total_samples = (len(dataset.infos) if config.data.get('cbgs_match_original_length')
                         else len(dataset))
        del dataset
        callbacks.insert(0, EMACallback(
            total_samples * config.runtime.max_epochs,
            dirpath=checkpoint_dir / 'ema',
            keep_last=3,
            every_n_epochs=config.checkpoint.every_n_epochs,
        ))

    world_size = config.runtime.gpus * config.runtime.num_nodes
    strategy = (
        DDPStrategy(
            find_unused_parameters=config.runtime.find_unused_parameters,
            static_graph=config.runtime.ddp_static_graph,
            process_group_backend=config.runtime.distributed_backend,
            timeout=timedelta(hours=2),
        )
        if world_size > 1 else 'auto'
    )
    trainer_kwargs = dict(
        max_epochs=config.runtime.max_epochs,
        devices=config.runtime.gpus,
        num_nodes=config.runtime.num_nodes,
        accelerator='gpu',
        strategy=strategy,
        num_sanity_val_steps=0,
        gradient_clip_val=config.runtime.gradient_clip_val,
        gradient_clip_algorithm='norm',
        accumulate_grad_batches=config.runtime.accumulate_grad_batches,
        deterministic=config.runtime.deterministic,
        limit_val_batches=0,
        enable_checkpointing=not for_evaluation,
        precision=precision_map.get(
            str(config.runtime.precision), config.runtime.precision),
        reload_dataloaders_every_n_epochs=1,
        default_root_dir=config.runtime.output_dir,
        callbacks=callbacks,
    )
    if config.runtime.limit_train_batches is not None:
        trainer_kwargs['limit_train_batches'] = config.runtime.limit_train_batches
    if config.runtime.limit_test_batches is not None:
        trainer_kwargs['limit_test_batches'] = config.runtime.limit_test_batches
    return pl.Trainer(**trainer_kwargs)
