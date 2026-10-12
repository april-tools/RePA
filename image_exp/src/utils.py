"""Contains utility function.

Such as the patching transformation and the circuit building function.
"""

from __future__ import annotations

import functools
import logging
import os
import socket
import sys
from collections.abc import Callable
from datetime import datetime
from typing import Any

import pandas as pd
import torch
import yaml
from cirkit.symbolic.circuit import Circuit
from cirkit.symbolic.parameters import mixing_weight_factory
from cirkit.templates import data_modalities, utils
from cirkit.templates.region_graph import RegionGraph
from cirkit.templates.region_graph.algorithms.utils import tree2rg
from lightning import Callback
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data.dataloader import DataLoader
from torch.utils.flop_counter import FlopCounterMode
from torchvision.utils import save_image

from src.orchestrator import get_config_key


def patch_circuit_factory(
    kernel_size: tuple[int, int],
    channel: int,
    region_graph: str,
    layer_type: str,
    num_units: int,
    num_classes: int = 1,
    **kwargs,
) -> Circuit:
    """Build the circuit for the given configuration.

    Args:
        kernel_size: Size of the image the circuit will use
        channel: Number of channels in the input data
        region_graph: region graph ("quad-tree-2", "quad-graph", "chow-liu-tree"
        layer_type: sum product layer ("cp", "cp-t")
        num_units: value of $$K$$
        num_classes: number of outputs
        **kwargs: other arguments like `clt_tree`: the predecessor list defining the tree.

    Returns:
        the symbolic circuit

    Raises:
        ValueError: raised if using a chow-liu-tree without giving `clt_tree` kwargs.

    """
    if region_graph == "chow-liu-tree":
        if kwargs.get("clt_tree") is None:
            raise ValueError('Missing key "clt_tree" to create the CLT graph')
        return chow_liu_tree_factory(
            kwargs.pop("clt_tree"), layer_type, num_units, num_classes, **kwargs
        )

    return data_modalities.image_data(
        (channel, *kernel_size),
        region_graph=region_graph,
        input_layer="categorical" if not kwargs.get("use_sos", False) else "embedding",
        num_input_units=kwargs.get("num_input_units", num_units),
        sum_product_layer=layer_type,
        num_sum_units=num_units,
        num_classes=num_classes,
        **get_parameterization(**kwargs),
    )


def chow_liu_tree_factory(
    tree: list[int], layer_type: str, num_units: int, num_classes: int = 1, **kwargs
) -> Circuit:
    """Build a symbolic circuit for a given tree.

    Args:
        tree: the predecessor list defining the tree.
        layer_type: sum product layer ("cp", "cp-t")
        num_units: value of $$K$$
        num_classes: number of outputs
        **kwargs: other arguments for rg_to_circuit

    Returns:
        the symbolic circuit

    """
    logging.info("Converting the tree to a Region Graph")
    rg = tree2rg(tree)
    return rg_to_circuit(rg, layer_type, num_units, num_classes, **kwargs)


def rg_to_circuit(
    rg: RegionGraph, layer_type: str, num_units: int, num_classes: int = 1, **kwargs
) -> Circuit:
    """Build a symbolic circuit from a region graph.

    Args:
        rg: instance of a cirkit region graph
        layer_type: sum product layer ("cp", "cp-t")
        num_units: value of $$K$$
        num_classes: number of outputs
        **kwargs: other arguments for rg.build_circuit

    Returns:
        the symbolic circuit

    """
    use_em = kwargs.get("optimizer") == "EM"

    sum_weight_factory = utils.parameterization_to_factory(get_sum_param(use_em))
    nary_sum_weight_factory = functools.partial(
        mixing_weight_factory, param_factory=sum_weight_factory
    )
    logging.info("Building the final circuit")
    return rg.build_circuit(
        input_factory=utils.name_to_input_layer_factory(
            "categorical",
            probs_factory=utils.parameterization_to_factory(get_input_param(use_em)),
            num_categories=256,
        ),
        sum_product=layer_type,
        sum_weight_factory=sum_weight_factory,
        nary_sum_weight_factory=nary_sum_weight_factory,
        num_input_units=kwargs.get("num_input_units", num_units),
        num_sum_units=num_units,
        num_classes=num_classes,
        factorize_multivariate=True,
    )


def get_input_param(use_em: bool) -> utils.Parameterization:
    """Get the parameterization for the input layer.

    Args:
        use_em: wether the PC is trained with EM

    Returns:
        Parameterization object

    """
    if use_em:
        return utils.Parameterization(initialization="uniform", activation="none")
    else:
        return utils.Parameterization(initialization="normal", activation="softmax")


def get_sum_param(use_em: bool) -> utils.Parameterization:
    """Get the parameterization for the sum layers.

    Args:
        use_em: wether the PC is trained with EM

    Returns:
        Parameterization object

    """
    if use_em:
        return utils.Parameterization(initialization="uniform", activation="none")
    else:
        return utils.Parameterization(initialization="normal", activation="softmax")


def get_parameterization(
    use_pic: bool = False, use_sos: bool = False, **kwargs
) -> dict[str, Any]:
    """Create the parameterization argument fed to templates function.

    Args:
        use_pic: wether the PC is a PIC
        use_sos: wether the PC is a SOS
        **kwargs: the rest of the full config dict
    Returns:
        The argument for the template function

    """
    if use_pic:
        return {
            "sum_weight_param": utils.Parameterization(
                initialization="normal", activation="none"
            )
        }
    elif use_sos:
        return {
            "sum_weight_param": utils.Parameterization(
                dtype="complex", initialization="uniform"
            ),
            "input_params": {
                "weight": utils.Parameterization(
                    dtype="complex", initialization="uniform"
                ),
            },
        }
    elif kwargs.get("optimizer") == "EM":
        return {
            "sum_weight_param": get_sum_param(True),
            "input_params": {"probs": get_input_param(True)},
        }
    else:
        return {"sum_weight_param": get_sum_param(False)}


def circuit_factory(
    circuit_type: str,
    *,
    image_size: tuple[int, int],
    kernel_size: tuple[int, int] | None = None,
    **kwargs,
) -> tuple[str, Circuit]:
    """Create the circuit and the associated unique experiment key.

    Args:
        circuit_type: Type of the circuit, can be "full", "patch" (IPA) or "recurse" (RePA)
        image_size: Height and width of the image
        kernel_size: Height and width of the patch (if using patches)
        **kwargs: the rest of the full config dict

    Returns:
        Config key, Symbolic circuit

    """
    name = get_config_key(circuit_type=circuit_type, kernel_size=kernel_size, **kwargs)
    if circuit_type == "patch" and kernel_size is not None:
        return name, patch_circuit_factory(kernel_size, **kwargs)
    else:
        return name, patch_circuit_factory(image_size, **kwargs)


def dataloader_to_tensor(
    loader: DataLoader, device: str | None = None, num_samples: int = -1
) -> torch.Tensor:
    """Retrieve samples for a dataloader.

    Args:
        loader: The dataloader to use
        device: Device to transfer data on
        num_samples: Number of samples

    Returns:
        Tensor of size (S,C,H,W) where S is `num_samples`

    """
    batches = []
    for batch in loader:
        # handle (features, labels) or single-tensor batches
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        if device is not None:
            x = x.to(device)
        batches.append(x)
        if len(batches) * x.shape[0] > num_samples and num_samples != -1:
            break
    return torch.cat(batches, dim=0)


def patchify(
    kernel_size: tuple[int, int] | int,
    stride: tuple[int, int] | int,
    compile: bool = True,
    contiguous_output: bool = False,
) -> Callable[[torch.Tensor, bool | None], torch.Tensor]:
    """Create a transform that create patches of a given size and stride.

    Args:
        kernel_size: Size of the patch, if a single integer is provided, assumes square patches
        stride: Size of the stride, if a single integer is provided, assumes square patches
        compile: Wether the function should be compiled using torch.compile
        contiguous_output: Wether to force the output to be contiguous

    Returns:
        The patch transform function

    """
    kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    sh, sw = (stride, stride) if isinstance(stride, int) else stride

    def _patchify(image: torch.Tensor, one_patch: bool = False) -> torch.Tensor:
        """Return the patches for a given image or batch of images.

        Args:
            image: can be a single image (C,H,W) or a batches one (B,C,H,W)
            one_patch: Wether to return all patches or a single random one

        Returns:
            batches patches (B,C,kernel_size, kernel_size) where B is different from the original batch size.

        """
        # Accept (C,H,W) or (B,C,H,W)

        # Ensure contiguous NCHW for predictable strides
        x = image.contiguous()  # (B,C,H,W)
        B, C, H, W = x.shape

        # Number of patches along H/W
        Lh = (H - kh) // sh + 1
        Lw = (W - kw) // sw + 1

        # Create a zero-copy view: (B, C, Lh, Lw, kh, kw)
        sN, sC, sH, sW = x.stride()
        patches = x.as_strided(
            size=(B, C, Lh, Lw, kh, kw),
            stride=(sN, sC, sH * sh, sW * sw, sH, sW),
        )
        # Reorder to (B, P, C, kh, kw) where P = Lh*Lw
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(B, Lh * Lw, C, kh, kw)
        if one_patch:
            n_patch = patches.shape[1]
            patches = patches[torch.arange(B), torch.randint(0, n_patch, (B,))]
        patches = patches.reshape(-1, C, kh, kw)

        if contiguous_output:
            patches = (
                patches.contiguous()
            )  # materialize if the next ops need contiguous

        return patches

    if compile:
        _patchify = torch.compile(_patchify, fullgraph=True, dynamic=False)
    return _patchify


def unpatchify(
    image_size: tuple[int, int],
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    channel: int,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Create the transform to regroup patches into a single image.

    Args:
        image_size: Size of the image to reconstruct
        kernel_size: Size of the patches
        stride: Size of the stride
        channel: Number of channels for the image.

    Returns:
        Transform function

    """
    H, W = image_size
    kh, kw = kernel_size
    sh, sw = stride

    def _unpatchify(patches: torch.Tensor):
        """Group patches into images.

        Args:
            patches: can be in a flattened format (B,N) or in a patch format (B,C,*kernel_size)

        Returns:
            Images of size (B,C,*image_size)

        """
        if patches.dim() == 2:
            # flatten -> (N, C, kh, kw)
            patches = patches.view(-1, channel, kh, kw)

        Bpatch = patches.shape[0]

        Lh = (H - kh) // sh + 1
        Lw = (W - kw) // sw + 1
        patches_per_image = Lh * Lw
        assert Bpatch % patches_per_image == 0, (
            "Total patches not divisible by patches_per_image"
        )

        n_images = Bpatch // patches_per_image
        patches = patches.view(n_images, patches_per_image, channel, kh, kw)

        images = torch.zeros(
            (n_images, channel, H, W), dtype=patches.dtype, device=patches.device
        )

        for ih in range(Lh):
            for iw in range(Lw):
                patch_idx = ih * Lw + iw
                h0 = ih * sh
                w0 = iw * sw
                images[:, :, h0 : h0 + kh, w0 : w0 + kw] = patches[:, patch_idx]
        return images

    return _unpatchify


def new_csv_logger(key: str, exp_dir: str | None = None) -> LocalLogger:
    """Create a new logger for the experiment.

    Args:
        key: Unique key identifier
        exp_dir: Experiment directory

    Returns:
        A lightning compatible logger

    """
    save_dir = os.path.join(exp_dir, "runs") if exp_dir is not None else "./runs"
    csv_logger = LocalLogger(
        save_dir=save_dir,
        name=key,
    )
    return csv_logger


def open_csv_logger(exp_dir: str, key: str, version: int | str | None) -> LocalLogger:
    """Open an existing experiment as a new logger object.

    Args:
        exp_dir: Experiment directory
        key: Unique key identifier
        version: Experiment version

    Returns:
        A lightning compatible logger

    """
    csv_logger = LocalLogger(exp_dir, key, version=version)
    return csv_logger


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


def write_summary_yaml(path: str, data: dict[str, Any]):
    """Dump dictionnary data to a yaml file.

    Args:
        path: File to write
        data: Data to dump

    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(data, f)


def get_gpu_info() -> dict[str, Any]:
    """Return a dict with multiple GPU infos.

    Returns:
        Dict containing the device index, availability, name, total memory, multi processor count and compute capability

    """
    if not torch.cuda.is_available():
        return {"available": False}

    gpu_id = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(gpu_id)

    return {
        "available": True,
        "device_index": gpu_id,
        "name": props.name,
        "total_memory_gb": round(props.total_memory / 1e9, 2),
        "multi_processor_count": props.multi_processor_count,
        "compute_capability": f"{props.major}.{props.minor}",
    }


class LocalLogger(CSVLogger):
    """Extension of Lighning's CSV logger to keep data local.

    Attributes:
        can_log_status: wether the logger can log the status of the experiment. Needs to be toggled right before starting the actual experiment.
        summary_path: Path to the summary.yaml file
        start_time: Experiment start time

    """

    def __init__(
        self,
        save_dir: str,
        name: str,
        version: int | str | None = None,
        prefix: str = "",
        flush_logs_every_n_steps: int = 100,
    ):
        """Initialize the logger.

        Args:
            save_dir: Root directory of the experiment
            name: Name of the current run
            version: Version of the run
            prefix: A prefix to add to the name
            flush_logs_every_n_steps: Number of step to wait before flushing data to files

        """
        super().__init__(
            save_dir=save_dir,
            name=name,
            version=version,
            prefix=prefix,
            flush_logs_every_n_steps=flush_logs_every_n_steps,
        )
        self.can_log_status = False
        self.summary_path = os.path.join(self.log_dir, "summary.yaml")
        self.start_time = datetime.now()
        # Initial record of experiment metadata
        if not os.path.exists(self.summary_path):
            self.summary = {
                "hostname": socket.gethostname(),
                "python_version": sys.version.replace("\n", " "),
                "command": " ".join(sys.argv),
                "start_datetime": self.start_time.isoformat(),
                "gpu": get_gpu_info(),
                "status": "RUNNING",
            }

            write_summary_yaml(self.summary_path, self.summary)
        else:
            with open(self.summary_path, "rb") as f:
                self.summary = yaml.safe_load(f)
                self.summary["status"] = "TESTING"

    @property
    def sample_dir(self) -> str:
        """Get the directory to store samples.

        Returns:
            Directory path

        """
        save_sample_dir = os.path.join(self.log_dir, "samples")

        os.makedirs(save_sample_dir, exist_ok=True)
        return save_sample_dir

    def get_file_path(self, filename: str) -> str:
        """Get path to save a given file.

        Args:
            filename: file to save

        Returns:
            Full path

        """
        return os.path.join(self.log_dir, filename)

    def delete_file(self, filename: str):
        """Remove a file by name.

        Args:
            filename: Name of the file to remove

        """
        path = self.get_file_path(filename)
        if os.path.exists(path):
            os.remove(self.get_file_path(filename))

    def log_samples(self, samples: torch.Tensor):
        """Save samples.

        Args:
            samples: Sample tensor

        """
        img_samples = samples / 255.0 if samples.max() > 1 else samples
        for idx, img in enumerate(img_samples):
            file_path = os.path.join(self.sample_dir, f"sample_{idx}.png")
            save_image(img, file_path)

    def log_sample_metrics(self, metrics: dict):
        """Log the metrics related to sampling.

        Args:
            metrics: dictionnary of metrics

        """
        data = pd.DataFrame([metrics])
        data.to_csv(os.path.join(self.log_dir, "sampling_metrics.csv"))

    def log_time(self, metrics: dict):
        """Log metrics related to performances.

        Args:
            metrics: dictionnary of metrics

        """
        time_path = self.get_file_path("time.csv")
        data = pd.DataFrame([metrics])
        if os.path.exists(time_path):
            data = pd.concat([pd.read_csv(time_path), data], axis=1)
        data.to_csv(time_path)

    def finalize(self, status: str):
        """Close the experiment on success or interruption."""
        # Only write the status if we have trained the model
        # This avoid writing the status when running the init time validation loop
        if self.can_log_status:
            self.summary["end_datetime"] = datetime.now().isoformat()

            if status == "success":
                self.summary["status"] = "SUCCESS"
            else:
                # lightning reports ANY interruption as "failed"
                self.summary["status"] = "FAILED"

            write_summary_yaml(self.summary_path, self.summary)

        super().finalize(status)


class StatusExceptionCallback(Callback):
    """Adds exception details to summary.yaml if the run fails."""

    def on_exception(self, trainer, pl_module, exception):
        """Update status when an exception is raised.

        Args:
            trainer : Lightning trainer object
            pl_module : Lightning module
            exception : Exception object

        """
        summary_path = trainer.logger.summary_path

        with open(summary_path) as f:
            data = yaml.safe_load(f)

        data["end_datetime"] = datetime.now().isoformat()
        data["status"] = "FAILED"
        data["exception"] = str(exception)

        write_summary_yaml(summary_path, data)
