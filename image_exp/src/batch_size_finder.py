"""Find optimal batch size."""

import logging
from typing import Any

import lightning as L


def find_and_set_batch_size(
    trainer: L.Trainer,
    model: L.LightningModule,
    datamodule: L.LightningDataModule,
    config: dict[str, Any],
):
    """Find optimal train and validation batch size to maximize memory.

    Args:
        trainer: Lightning trainer
        model: Lightning module
        datamodule: Lightning data module
        config: Experiment configuration dictionnary

    """
    from math import ceil

    from lightning.pytorch.tuner import Tuner

    objective = (
        config["batch_size"]
        * config.get("accumulate_grad_em", 1)
        * config.get("accumulate_grad", 1)
    )
    trainer.accumulate_grad_batches = 1
    datamodule.batch_size = 1
    datamodule.val_batch_size = 1
    tuner = Tuner(trainer)

    tuner.scale_batch_size(
        model,
        datamodule=datamodule,
        mode="binsearch",
        init_val=1,
        max_trials=20,
        steps_per_trial=3,
        batch_arg_name="batch_size",
        margin=0.15,
        max_val=ceil(objective + objective * 0.1),  # accounts for margin
    )
    found = min(objective, datamodule.batch_size)
    accum_steps = max(1, ceil(objective / found))
    datamodule.batch_size = objective // accum_steps

    datamodule.val_batch_size = 1
    tuner.scale_batch_size(
        model,
        datamodule=datamodule,
        mode="binsearch",
        init_val=1,
        max_trials=20,
        steps_per_trial=3,
        batch_arg_name="val_batch_size",
        method="validate",
        margin=0.15,
        max_val=ceil(objective + objective * 0.1),  # accounts for margin
    )

    if model.use_em:
        model.em_optimizer.grad_acc = accum_steps
        model.config["accumulate_grad_em"] = accum_steps
        trainer.log_every_n_steps = accum_steps
    else:
        trainer.accumulate_grad_batches = accum_steps

    logging.info(
        f"Corrected batch size: {datamodule.batch_size}, accumulation steps: {accum_steps}, effective: {datamodule.batch_size * accum_steps}"
    )
    logging.info(f"Final validation step: {datamodule.val_batch_size}")
