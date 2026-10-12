"""Sample every model in an experience and compute metrics."""

import glob
import logging
import os
from collections.abc import Callable

import torch
import tqdm
from torch.utils.data.dataloader import DataLoader
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

from benchmark_logic import BenchPCImage
from src.colours import Ycc2RgbLossless
from src.sampling import sample
from src.utils import open_csv_logger, unpatchify


@torch.no_grad()
def bench_sampling_experiment(experiment_path: str, use_gpu: bool = False):
    """Retrieve and log samples and sampling metric for every run in experiment.

    Args:
        experiment_path : Path to experiment root
        use_gpu : Wether the sampling procedure can use GPU

    """
    from src.benchmark_logic import load_checkpoint

    num_samples = 10_000
    to_save = 50
    # load experiment and list runs
    experiments = os.listdir(os.path.join(experiment_path, "runs"))
    device = "cpu"
    if use_gpu:
        device = "cuda"
    # for each run, load model and generate samples (either cpu or gpu)
    for idx, exp in enumerate(experiments):
        checkpoints = glob.glob(
            os.path.join(
                experiment_path, "runs", exp, "version_*", "checkpoints", "*.ckpt"
            )
        )
        if len(checkpoints) == 0:
            logging.info("No checkpoints")
        else:
            try:
                logging.info(f"Loading module ({idx}/{len(experiments)})")
                module = load_checkpoint(checkpoints[0]).to(device)

                update, compute = sampling_metrics(device, module.config["image_size"])

                logging.info(f"Loaded module with params : {module.config}")
                version = int(checkpoints[0].split("/")[-3].split("_")[-1])
                logger = open_csv_logger(
                    os.path.join(experiment_path, "runs"), exp, version
                )
                logging.info(f"start sampling {num_samples} images")

                for i in tqdm.trange(0, num_samples, 250):
                    samples = sample_from_module(module, 250)
                    if i == 0:
                        logger.log_samples(samples[:to_save])
                    update(samples, real=False)

                logging.info("Retrieving data")
                real_loader = _build_real_loader(module, 250)
                real_iter = iter(real_loader)
                for _i in tqdm.trange(0, num_samples, 250):
                    try:
                        batch = next(real_iter)
                    except StopIteration:  # loop the loader if it runs dry
                        real_iter = iter(real_loader)
                        batch = next(real_iter)

                    x = batch[0] if isinstance(batch, (list, tuple)) else batch
                    update(x.to(torch.uint8), real=True)

                logging.info("Get metrics")
                results = compute()

                logging.info(f"Sampling metrics {results}")
                logger.log_sample_metrics(results)
            except Exception as e:
                logging.exception(f"Sampling Failed for {checkpoints[0]} : {e}")


def sample_from_module(module: BenchPCImage, num_samples: int) -> torch.Tensor:
    """Sample a given number of image from a PC.

    Args:
        module: Lightning module for the PC
        num_samples: Number of images to sample

    Returns:
        Samples

    """
    reverse = Ycc2RgbLossless()
    unpatch_fn = unpatchify(
        module.image_size,
        module.kernel_size,
        module.kernel_size,
        module.channel,
    )
    if module.circuit_type == "patch" or module.circuit_type == "recurse":
        num_samples *= module.patch_per_img
    samples = sample(module.circuit, num_samples=num_samples, map=True)

    samples = samples.cpu()
    if module.circuit_type == "patch" or module.circuit_type == "recurse":
        final_sample = unpatch_fn(samples)  # (N, C, H, W)
    else:
        final_sample = samples.view(-1, module.channel, *module.image_size)

    if module.config.get("colour_transform", None) == "ycc_lossless":
        final_sample = final_sample.to(torch.int32)
        final_sample = torch.stack(
            [reverse(final_sample[i]) for i in range(final_sample.shape[0])]
        )
        final_sample = final_sample.to(torch.uint8)
    return final_sample


def _build_real_loader(module: BenchPCImage, batch_size: int) -> DataLoader:
    """Create the dataloader once and reuse it across the whole experiment."""
    from copy import copy

    from src.dataset import retrieve_datamodule

    config = copy(module.config)
    config["colour_transform"] = None  # keep raw pixel values
    datamodule = retrieve_datamodule(config)
    datamodule.batch_size = batch_size
    datamodule.val_batch_size = batch_size
    datamodule.setup("test")

    # Return a loader with persistent_workers so workers aren't respawned per epoch
    loader = datamodule.test_dataloader()
    return loader


def sampling_metrics(
    device: str, image_size: tuple[int, int, int]
) -> tuple[Callable[[torch.Tensor, bool], None], Callable[[], dict[str, float]]]:
    """Create closure to update and compute both FID and KID.

    Args:
        device: Device used for the metrics
        image_size: Size of an image

    Returns:
        Update function, Compute function

    """
    fid = FrechetInceptionDistance(input_img_size=image_size).to(device)

    kid = KernelInceptionDistance().to(device)

    def update(samples: torch.Tensor, real: bool):
        """Add the samples or the real images to the metrics.

        Args:
            samples: Samples or real data
            real: Wether the data provided is real or generated

        """
        torch.cuda.empty_cache()
        samples = samples.to(torch.uint8).to(device)
        kid.update(samples, real=real)
        fid.update(samples, real=real)

    def compute() -> dict[str, float]:
        """Compute the final metrics.

        Returns:
            The final metrics.

        """
        kid_metrics = kid.compute()
        fid_metrics = fid.compute()
        return {
            "KID_mean": kid_metrics[0].item(),
            "KID_std": kid_metrics[1].item(),
            "FID": fid_metrics.item(),
        }

    return update, compute
