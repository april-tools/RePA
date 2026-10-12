import logging

import torch
from lightning import Callback
from torch.utils.flop_counter import FlopCounterMode

from src.logger import LocalLogger


class PerformanceCallback(Callback):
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

    def on_train_start(self, trainer, pl_module):
        """Reset memory stats when training loop starts."""
        torch.cuda.memory.reset_peak_memory_stats()
        self.batch = None

    def on_train_end(self, trainer, pl_module):
        """Log peak memory and flops."""
        try:
            peak_memory = torch.cuda.memory.max_memory_allocated(pl_module.device) / 1e9

            circuit_cpu = pl_module.model.cpu()

            flops_forward = get_flops(circuit_cpu, self.batch, with_backward=False)
            flops_train = get_flops(circuit_cpu, self.batch, with_backward=True)

            pl_module.model.to(pl_module.device)

            self.logger.log_dict(
                {
                    "flops_train": flops_train * self.batch.shape[0],
                    "flops_test": flops_forward * self.batch.shape[0],
                    "max_train_memory": peak_memory,
                },
                name="perf",
            )
        except Exception as e:
            logging.exception(f"SpeedCallback: flop count failed: {e}")

    def on_test_batch_start(self, trainer, pl_module, batch, *args, **kwargs):
        """Create events for timing."""
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.start.record(torch.cuda.current_stream(pl_module.device))
        if self.batch is None:
            self.batch = batch[0].cpu()

    def on_test_batch_end(self, trainer, pl_module, *args, **kwargs):
        """Record time."""
        self.end.record(torch.cuda.current_stream(pl_module.device))
        torch.cuda.synchronize(pl_module.device)
        self.test_time.append(self.start.elapsed_time(self.end) * 1e-3)

    def on_test_start(self, trainer, pl_module):
        """Reset memory stats when test loop starts."""
        torch.cuda.memory.reset_peak_memory_stats()
        self.batch = None

    def on_test_end(self, trainer, pl_module):
        """Log peak memory and time."""
        self.logger.log_dict(
            {
                "number_parameters": sum(
                    p.numel() for p in pl_module.model.parameters() if p.requires_grad
                ),
                "max_test_memory": torch.cuda.memory.max_memory_allocated(
                    pl_module.device
                )
                / 1e9,
                "test_step_time": torch.tensor([self.test_time]).float().mean().item(),
            },
            name="perf",
        )

    def on_train_batch_start(self, trainer, pl_module, batch, *args, **kwargs):
        """Create events for timing."""
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.start.record(torch.cuda.current_stream(pl_module.device))

    def on_train_batch_end(self, trainer, pl_module, *args, **kwargs):
        """Record time."""
        self.end.record(torch.cuda.current_stream(pl_module.device))
        torch.cuda.synchronize(pl_module.device)
        self.train_time.append(self.start.elapsed_time(self.end) * 1e-3)

    def on_validation_batch_start(self, trainer, pl_module, batch, *args, **kwargs):
        """Create events for timing."""
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.start.record(torch.cuda.current_stream(pl_module.device))
        if self.batch is None:
            self.batch = batch[0].cpu()

    def on_validation_batch_end(self, trainer, pl_module, *args, **kwargs):
        """Record time."""
        self.end.record(torch.cuda.current_stream(pl_module.device))
        torch.cuda.synchronize(pl_module.device)
        self.val_time.append(self.start.elapsed_time(self.end) * 1e-3)

    def on_fit_end(self, trainer, pl_module, *args, **kwargs):
        """Log time."""
        self.logger.log_dict(
            {
                "train_step_time": torch.tensor([self.train_time])
                .float()
                .mean()
                .item(),
                "val_step_time": torch.tensor([self.val_time]).float().mean().item(),
            },
            name="perf",
        )


def get_flops(
    model: torch.nn.Module, inp: torch.Tensor, with_backward: bool = False
) -> int:
    """Compute the amount of Flops used to process given data.

    Args:
        model: Model to use
        inp: Data to process
        with_backward: Wether to include a backward pass

    Returns:
       Amount of flops

    """
    istrain = model.training
    model.eval()

    inp = inp if isinstance(inp, torch.Tensor) else torch.randn(inp)

    flop_counter = FlopCounterMode(mods=model, display=False, depth=None)
    with flop_counter:
        if with_backward:
            model(inp).sum().backward()
        else:
            model(inp)
    total_flops = flop_counter.get_total_flops()
    if istrain:
        model.train()
    return total_flops
