import logging
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import submitit
import torch
from lightning import Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from rich.pretty import pretty_repr

from src.config_classes import TrainConfig
from src.dataset.dataset import get_datamodule
from src.eval import eval_perf, eval_samples
from src.logger import LocalLogger
from src.train_module import TrainGenModel


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ExpLauncher:
    """Simple callable to work with submitit"""

    train_module = None

    def create_tmp(self):
        import os
        import subprocess
        import tempfile
        from pathlib import Path

        if Path("/disk/scratch/s2893001").exists():
            tmp = Path("/home/s2893001/tmp") / os.environ.get(
                "SLURM_JOB_ID", "interactive"
            )
            tmp.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["lfs", "setstripe", "-i", "2", "-c", "1", str(tmp)], check=True
            )
            os.environ["TMPDIR"] = str(tmp)
            os.environ["TMP"] = str(tmp)
            os.environ["TEMP"] = str(tmp)
            tempfile.tempdir = str(tmp)

    def __call__(
        self,
        train_config: TrainConfig,
        experiment_dir: Path,
        resume_ckpt: Path | None = None,
    ):
        self.create_tmp()
        logging.info(f"Current config: {pretty_repr(train_config, expand_all=True)}")
        self.train_config = train_config
        self.experiment_dir = experiment_dir

        set_seeds(train_config.seed)
        torch.set_float32_matmul_precision("high")
        datamodule = get_datamodule(train_config)
        datamodule.setup("train")
        data_info = datamodule.data_info
        train_mod = TrainGenModel(train_config, data_info)
        self.train_module = train_mod
        logger = LocalLogger(experiment_dir, train_config.key, hash(train_config))

        self.checkpoint_callback = ModelCheckpoint(
            monitor="val_loss", mode="min", save_top_k=1
        )
        early_stop = EarlyStopping(
            monitor="val_loss",
            mode="min",
            min_delta=train_config.stopping_delta,
            patience=train_config.patience,
        )
        lr_monitor = LearningRateMonitor()
        trainer = Trainer(
            accelerator=train_config.accelerator,
            devices=train_config.device,
            logger=logger,
            max_epochs=train_config.epochs,
            default_root_dir=logger.log_dir,
            num_sanity_val_steps=5,
            callbacks=[self.checkpoint_callback, early_stop, lr_monitor],
            inference_mode=True,
        )

        try:
            if resume_ckpt is not None:
                trainer.fit(train_mod, ckpt_path=resume_ckpt)
            else:
                trainer.validate(train_mod, datamodule=datamodule)
                logger.can_log_status = True  # Enable status logging for tracking
                trainer.fit(train_mod, datamodule=datamodule)

            best_ckpt_path = self.checkpoint_callback.best_model_path
            del train_mod
            import gc

            gc.collect()
            torch.cuda.empty_cache()

            test_mod = TrainGenModel.load_from_checkpoint(best_ckpt_path)
            logging.info("Starting test !")
            trainer.test(test_mod, datamodule=datamodule)

        except Exception as e:
            import traceback

            tb = traceback.format_exc()
            logger.summary["exception_type"] = e.__class__.__name__
            logger.summary["exception"] = str(e)
            logger.summary["trace"] = tb
            logger.summary["end_datetime"] = datetime.now().isoformat()
            logger.summary["train_status"] = "FAILED"
            logger.flush_summary()
            logging.exception(f"Error Caught: {e}")
            return

        eval_samples(test_mod, datamodule, logger)
        eval_perf(test_mod, datamodule, logger)

        self.trim_checkpoint()

    def checkpoint(
        self, *args: Any, **kwargs: Any
    ) -> submitit.helpers.DelayedSubmission:
        logging.info("Resubmitting the job!")
        return submitit.helpers.DelayedSubmission(
            ExpLauncher(),
            self.train_config,
            self.experiment_dir,
            self.checkpoint_callback.last_model_path,
        )  # submits to requeuing

    def trim_checkpoint(self):
        best_full_path = self.checkpoint_callback.best_model_path
        ckpt = torch.load(best_full_path, map_location="cpu", weights_only=False)
        slim_ckpt = {
            "state_dict": ckpt["state_dict"],
        }
        for key in ["hyper_parameters", "pytorch-lightning_version"]:
            if key in ckpt:
                slim_ckpt[key] = ckpt[key]

        torch.save(slim_ckpt, best_full_path)
