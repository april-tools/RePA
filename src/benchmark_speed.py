"""Benchmark efficiency for an existing experiment."""

import glob
import logging
import os

import lightning as L
import torch
from lightning import Callback

from src.utils import LocalLogger, get_flops, open_csv_logger


class SpeedCallback(Callback):
    """Measure speed, memory and flops for the model."""

    def __init__(self, logger: LocalLogger):
        """Initialize the callback.

        Args:
            logger : Run's logger

        """
        super().__init__()
        self.val_time = []
        self.train_time = []
        self.test_time = []
        self.logger = logger
        self.logger.delete_file("time.csv")

    def on_train_start(self, trainer, pl_module):
        """Reset memory stats when training loop starts."""
        torch.cuda.memory.reset_peak_memory_stats()
        self.batch_shape = None

    def on_train_end(self, trainer, pl_module):
        """Log peak memory and flops."""
        try:
            peak_memory = torch.cuda.memory.max_memory_allocated(pl_module.device) / 1e9

            single_batch = torch.randint(0, 255, (1, *self.batch_shape[1:]))
            circuit_cpu = pl_module.circuit.cpu()
            prepared = pl_module.prepare_batch(single_batch)

            flops_forward = get_flops(circuit_cpu, prepared, with_backward=False)
            flops_train = get_flops(circuit_cpu, prepared, with_backward=True)

            pl_module.circuit.to(pl_module.device)

            self.logger.log_time(
                {
                    "flops_train": flops_train * self.batch_shape[0],
                    "flops_test": flops_forward * self.batch_shape[0],
                    "max_train_memory": peak_memory,
                }
            )
        except Exception as e:
            logging.exception(f"SpeedCallback: flop count failed: {e}")

    def on_test_batch_start(self, trainer, pl_module, batch, *args, **kwargs):
        """Create events for timing."""
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.start.record(torch.cuda.current_stream(pl_module.device))
        if self.batch_shape is None:
            self.batch_shape = batch.shape

    def on_test_batch_end(self, trainer, pl_module, *args, **kwargs):
        """Record time."""
        self.end.record(torch.cuda.current_stream(pl_module.device))
        torch.cuda.synchronize(pl_module.device)
        self.test_time.append(self.start.elapsed_time(self.end) * 1e-3)

    def on_test_start(self, trainer, pl_module):
        """Reset memory stats when test loop starts."""
        torch.cuda.memory.reset_peak_memory_stats()
        self.batch_shape = None

    def on_test_end(self, trainer, pl_module):
        """Log peak memory and time."""
        self.logger.log_time(
            {
                "number_parameters": sum(
                    p.numel() for p in pl_module.circuit.parameters() if p.requires_grad
                ),
                "max_test_memory": torch.cuda.memory.max_memory_allocated(
                    pl_module.device
                )
                / 1e9,
                "test_step_time": torch.tensor([self.test_time]).float().mean().item(),
            }
        )

    def on_train_batch_start(self, trainer, pl_module, batch, *args, **kwargs):
        """Create events for timing."""
        if self.batch_shape is None:
            self.batch_shape = batch.shape
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.start.record(torch.cuda.current_stream(pl_module.device))

    def on_train_batch_end(self, trainer, pl_module, *args, **kwargs):
        """Record time."""
        self.end.record(torch.cuda.current_stream(pl_module.device))
        torch.cuda.synchronize(pl_module.device)
        self.train_time.append(self.start.elapsed_time(self.end) * 1e-3)

    def on_validation_batch_start(self, trainer, pl_module, *args, **kwargs):
        """Create events for timing."""
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.start.record(torch.cuda.current_stream(pl_module.device))

    def on_validation_batch_end(self, trainer, pl_module, *args, **kwargs):
        """Record time."""
        self.end.record(torch.cuda.current_stream(pl_module.device))
        torch.cuda.synchronize(pl_module.device)
        self.val_time.append(self.start.elapsed_time(self.end) * 1e-3)

    def on_fit_end(self, trainer, pl_module, *args, **kwargs):
        """Log time."""
        self.logger.log_time(
            {
                "train_step_time": torch.tensor([self.train_time])
                .float()
                .mean()
                .item(),
                "val_step_time": torch.tensor([self.val_time]).float().mean().item(),
            }
        )


def bench_speed_experiment(experiment_path: str):
    """Benchmark our efficiency metric for every runs in the experiment.

    Args:
        experiment_path: Path to experiment's root

    """
    from src.benchmark_logic import load_checkpoint
    from src.dataset import retrieve_datamodule

    experiments = os.listdir(os.path.join(experiment_path, "runs"))

    # for each run, load model and generate samples (either cpu or gpu)
    for exp in experiments:
        checkpoints = glob.glob(
            os.path.join(
                experiment_path, "runs", exp, "version_*", "checkpoints", "*.ckpt"
            )
        )
        if len(checkpoints) == 0:
            logging.info("No checkpoints")
        else:
            logging.info("Loading module")
            module = load_checkpoint(checkpoints[0]).to("cpu")
            module.one_patch = False
            version = int(checkpoints[0].split("/")[-3].split("_")[-1])
            logger = open_csv_logger(
                os.path.join(experiment_path, "runs"), exp, version
            )
            logging.info("Retrieving data")
            datamodule = retrieve_datamodule(module.config)
            datamodule.batch_size = 32
            datamodule.val_batch_size = 32
            trainer = L.Trainer(
                enable_checkpointing=False,
                accelerator="gpu",
                devices=1,
                check_val_every_n_epoch=1,
                logger=False,
                max_epochs=1,
                callbacks=[SpeedCallback(logger)],
                num_sanity_val_steps=0,
                log_every_n_steps=0,
                inference_mode=True,
                enable_progress_bar=True,
                limit_train_batches=200,
                limit_val_batches=200,
                limit_test_batches=200,
            )

            trainer.fit(module, datamodule=datamodule)
            trainer.test(module, datamodule=datamodule)
