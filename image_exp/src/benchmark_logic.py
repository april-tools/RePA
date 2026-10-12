"""Main file for training logic."""

import logging
import os
import random
from copy import copy
from datetime import datetime
from typing import Any

import dotenv
import lightning as L
import numpy as np
import torch
from cirkit.backend.torch.parameters.pic import pc2qpc
from cirkit.pipeline import PipelineContext
from cirkit.pipeline import compile as cirkit_compile
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from torch import optim

from src.dataset import retrieve_datamodule
from src.em_optimizer import (
    TorchCircuitEMOptimizer,
    normalize_weight,
    reinit_weight_pyjuice,
)
from src.monarch_layer import get_monarch_context
from src.share_param import (
    get_recurse_circ,
    share_param_like,
    test_parameter_sharing,
)
from src.sos import SumOfSquare
from src.utils import (
    StatusExceptionCallback,
    circuit_factory,
    dataloader_to_tensor,
    new_csv_logger,
    patch_circuit_factory,
    patchify,
    write_summary_yaml,
)

dotenv.load_dotenv()


class BenchPCImage(L.LightningModule):
    """Class representing a PC and all the logic to use patches."""

    def __init__(
        self,
        config: dict[str, Any],
        data_clt: torch.Tensor | None = None,
        clt_tree: np.ndarray | None = None,
    ):
        """Initialize the module.

        Args:
            config: A configuration dictionary
            data_clt: Optionnal data to compute a CLT tree
            clt_tree: A precomputed CLT tree as a predecessor list

        """
        super().__init__()

        if config["region_graph"] == "chow-liu-tree" and clt_tree is None:
            from src.hclt import get_hclt

            clt_tree = get_hclt(config["kernel_size"], config["channel"], data_clt)

        self.indepatch = config["circuit_type"] == "patch"
        self.key, self.symbolic_circuit = circuit_factory(**config, clt_tree=clt_tree)
        self.use_pic = config.get("use_pic", False)
        self.use_monarch = config.get("use_monarch", False)
        self.use_skip = config.get("use_skip", False)
        self.use_sos = config.get("use_sos", False)
        self.use_em = config.get("optimizer") == "EM"

        if config["circuit_type"] == "recurse":
            if "patch_ckpt" in config and config["region_graph"] == "chow-liu-tree":
                config["tree_chain"] = retrieve_recurse_trees(config)
            elif clt_tree is not None:
                config["tree_chain"] = [clt_tree]
            self.circuit, self.symbolic_circuit = get_recurse_circ(config)
            if "patch_ckpt" in config:
                patch_module = BenchPCImage.load_from_checkpoint(
                    config["patch_ckpt"], map_location="cpu"
                )
                share_param_like(
                    self.circuit,
                    patch_module.circuit,
                    should_init_mean=config.get("should_init_mean", False),
                    should_freeze=config.get("should_freeze", False),
                    sum_noise_magnitude=config.get("sum_noise_magnitude", 0),
                )
                assert test_parameter_sharing(
                    self.circuit,
                    patch_module.circuit,
                    (config["channel"], *config["kernel_size"]),
                    patch_module.kernel_size,
                ), "Parameter sharing failed, likelihood is not equal"
            self.kernel_size = config["kernel_size"]
            self.indepatch = True
            print(self.circuit)
        elif self.use_pic:
            self.circuit = cirkit_compile(
                self.symbolic_circuit,
                PipelineContext(semiring="lse-sum", fold=True, optimize=True),
            )
            logging.info("GET QPC PIC")
            logging.info("Num channels: %s", config["channel"])
            pc2qpc(
                self.circuit,
                integration_method="trapezoidal",
                net_dim=config["num_units"],
                num_channels=config["channel"],
            )
            self.kernel_size = config["kernel_size"]
        elif self.use_sos:
            self.circuit = SumOfSquare(
                [
                    circuit_factory(**config, clt_tree=clt_tree)[1]
                    for _ in range(config.get("num_squares", 1))
                ]
            )
            self.kernel_size = config["kernel_size"]

        elif self.use_monarch:
            with get_monarch_context(fold=True, optimize=True, semiring="lse-sum"):
                self.circuit = cirkit_compile(self.symbolic_circuit)
                input_conf = copy(config)
                input_conf["kernel_size"] = [1, 1]
                input_conf["region_graph"] = "quad-tree-2"
                input_circ = patch_circuit_factory(**input_conf)
                input_circ = cirkit_compile(input_circ)
                self.circuit.layers[0].probs = input_circ.layers[0].probs
                self.kernel_size = config["kernel_size"]
                print(self.circuit)
        else:
            self.circuit = cirkit_compile(self.symbolic_circuit)
            self.kernel_size = config["kernel_size"]

        if self.use_em and config["circuit_type"] != "composite":
            if config.get("init") == "pyjuice":
                reinit_weight_pyjuice(self.circuit)
            else:
                normalize_weight(self.circuit)
        self.patch_fn = patchify(self.kernel_size, self.kernel_size, compile=False)

        self.config = config
        self.circuit_type = self.config["circuit_type"]
        self.layer_type = self.config["layer_type"]
        self.region_graph = self.config["region_graph"]
        self.num_units = self.config["num_units"]
        self.lr = float(self.config["lr"])
        self.image_size = self.config["image_size"]
        self.channel = self.config["channel"]
        self.one_patch = self.config.get("one_patch", False)

        if self.circuit_type == "composite" or self.circuit_type == "shared":
            self.patch_per_img = 1
        else:
            self.patch_per_img = (self.image_size[0] // self.kernel_size[0]) * (
                self.image_size[1] // self.kernel_size[1]
            )
        logging.info("Patch per image: %s ", self.patch_per_img)

        if self.use_em:
            self.em_optimizer = None

        if isinstance(clt_tree, np.ndarray):
            clt_tree = clt_tree.tolist()
        self.save_hyperparameters(ignore=["data_clt"])

    def on_train_start(self):
        """Create loss accumulator."""
        self._accum_losses = []
        if self.use_em:
            assert self.em_optimizer is not None, "EM optimizer is None"

    def training_step(self, batch, batch_idx):
        """Perform one training step."""
        batch = self.prepare_batch(batch, training=True)

        if self.use_em:
            log_likelihoods = self.em_optimizer.log_likelihood(batch)
        else:
            log_likelihoods = self.circuit(batch)

        loss = -torch.mean(log_likelihoods.clone())

        scaled_loss = -torch.sum(log_likelihoods.clone()) / (
            batch.shape[0] / self.patch_per_img
        )
        self.log_train_loss(scaled_loss, batch_idx)
        if self.use_em:
            return log_likelihoods.sum()
        return loss

    def log_train_loss(self, loss, batch_idx):
        """Log train loss and bpd."""
        self._accum_losses.append(loss.detach().item())

        K = self.trainer.accumulate_grad_batches
        if len(self._accum_losses) == K:
            manual_mean = sum(self._accum_losses) / K
            self._accum_losses = []
            self.log_dict(
                {"train_loss": manual_mean, "train_bpd": self.get_bpd(manual_mean)},
            )

    def on_validation_epoch_start(self):
        """Create loss accumulator."""
        self.running_loss = []

    def validation_step(self, batch, batch_idx):
        """Compute one validation step."""
        batch = self.prepare_batch(batch)

        # Compute the log-likelihoods of the batch, by evaluating the circuit
        log_likelihoods = self.circuit(batch)

        # We take the negated average log-likelihood as loss
        loss = -torch.mean(log_likelihoods).item()
        if self.indepatch:
            self.running_loss.append(loss * self.patch_per_img)
        else:
            self.running_loss.append(loss)

    def on_validation_epoch_end(self):
        """Log validation loss and bpd after processing full dataset."""
        val_loss = sum(self.running_loss) / len(self.running_loss)
        self.log("val_loss", val_loss)
        self.log("val_bpd", self.get_bpd(val_loss))

    def on_test_epoch_start(self):
        """Create loss accumulator."""
        self.running_test_loss = []

    def prepare_batch(
        self, batch: torch.Tensor, training: bool = False
    ) -> torch.Tensor:
        """Prepare a batch by selecting data and creating patches if needed.

        Args:
            batch : Batch from the dataloader
            training : Wether it's a training batch or not

        Returns:
            Batch tensor ready for the model

        """
        if isinstance(batch, (list, tuple, dict)):
            batch, _ = batch

            # this is the test loop
            batch = self.patch_fn(batch, one_patch=(self.one_patch and training))
        BS = batch.shape[0]

        batch = batch.reshape(BS, -1).contiguous()
        return batch

    def test_step(self, batch, batch_idx):
        """Perform a single test step."""
        batch = self.prepare_batch(batch)
        log_likelihoods = self.circuit(batch)

        test_lls = -log_likelihoods.mean().item()
        if self.indepatch:
            self.running_test_loss.append(test_lls * self.patch_per_img)
        else:
            self.running_test_loss.append(test_lls)

    def on_test_epoch_end(self):
        """Log test loss and bpd after processing full dataset."""
        average_nll = sum(self.running_test_loss) / len(self.running_test_loss)
        self.log("test_loss", average_nll)
        self.log("test_bpd", self.get_bpd(average_nll))

    def get_bpd(self, average_nll: float):
        """Compute bpd from loss."""
        img_dim = self.channel * self.image_size[0] * self.image_size[1]
        return average_nll / (img_dim * np.log(2.0))

    def configure_optimizers(self):
        """Configure optimizer and lr schedulers."""
        if "weight_decay" in self.config:
            optimizer = optim.Adam(
                self.parameters(),
                lr=self.lr,
                weight_decay=float(self.config["weight_decay"]),
            )
        if self.config.get("optimizer", None) == "SGD":
            optimizer = optim.SGD(self.parameters(), lr=self.lr)

        elif self.config.get("optimizer", None) == "EM":
            self.em_optimizer = TorchCircuitEMOptimizer(
                self.circuit,
                params=self.circuit.parameters(),
                lr=self.lr,
                grad_acc=self.config.get("accumulate_grad_em", 0),
            )

            optimizer = self.em_optimizer
        else:
            optimizer = optim.Adam(self.parameters(), lr=self.lr)

        if "scheduler" in self.config and self.config["scheduler"] is not False:
            config_sc = self.config["scheduler"]
            if config_sc["name"] == "cosine_annealing":
                scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    optimizer,
                    T_0=int(config_sc["T_0"]),
                    T_mult=int(config_sc["T_mult"]),
                    eta_min=float(config_sc["eta_min"]),
                )
                return [optimizer], [
                    {
                        "scheduler": scheduler,
                        "interval": "step",
                        "frequency": self.config.get("accumulate_grad_em", 1),
                    }
                ]
            else:
                raise KeyError(f"Scheduler {config_sc['name']} is not defined")
        return optimizer


def retrieve_recurse_trees(config: dict[str, Any]) -> tuple[list[int], ...]:
    """Retrieve all the CLT necessary to build a RePA CLT circuit.

    We need it because we have to retrieve the CLT for each sub circuit.

    Args:
        config: The full config dictionnary

    Returns:
        List of predecessor list specifying the CLT for each layer of the RePA.
        First tree in tuple is the one closer to the image.

    """
    from src.hclt import load_from_checkpoint_path

    current_tree = load_from_checkpoint_path(
        config["path_trees"], config["patch_ckpt"], config["recurse_chain"][0]
    )
    config_ckpt = torch.load(config["patch_ckpt"], map_location="cpu")[
        "hyper_parameters"
    ]
    if "patch_ckpt" in config_ckpt["config"]:
        return (current_tree,) + retrieve_recurse_trees(config_ckpt["config"])
    else:
        return (current_tree, config_ckpt["clt_tree"])


def benchmark(
    config: dict[str, Any], datamodule: BenchPCImage, turn_off_logs: bool = False
):
    """Train, test and validate a PC.

    Args:
        config: Configuration dictionnary
        datamodule: Datamodule used for training,validating and testing
        turn_off_logs: Should lightning log text

    Returns:
        Config and metrics or None if failed

    """
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    early_stopping_delta = config.get("early_stopping_delta", 0)

    data_clt = None
    clt_tree = None
    if config["region_graph"] == "chow-liu-tree":
        if config.get("path_trees", False):
            from src.hclt import load_pregen_trees

            clt_tree = load_pregen_trees(config["path_trees"], config["kernel_size"])
            data_clt = None
        else:
            datamodule.setup("train")
            data_clt = dataloader_to_tensor(
                datamodule.train_dataloader(), num_samples=2000
            )

    light_mode = BenchPCImage(config, data_clt=data_clt, clt_tree=clt_tree)
    checkpoint_callback = ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=1)
    early_stop = EarlyStopping(
        monitor="val_loss", mode="min", min_delta=early_stopping_delta, patience=3
    )
    exception_callback = StatusExceptionCallback()
    lr_monitor = LearningRateMonitor()
    logger = new_csv_logger(light_mode.key, exp_dir=config["experiment_path"])

    log_conf = {}
    if turn_off_logs:
        log_conf["enable_model_summary"] = False

    callbacks = [
        lr_monitor,
        early_stop,
        checkpoint_callback,
        exception_callback,
    ]

    trainer = L.Trainer(
        accelerator="gpu",
        devices=1,
        check_val_every_n_epoch=1,
        logger=logger,
        max_epochs=300,
        callbacks=callbacks,
        num_sanity_val_steps=10,
        log_every_n_steps=config.get("accumulate_grad_em", 1),
        inference_mode=True,
        enable_progress_bar=False,
        default_root_dir=logger.log_dir,
        accumulate_grad_batches=config.get("accumulate_grad", 1),
        gradient_clip_val=config.get("gradient_clip", 0),
        **log_conf,
    )

    try:
        if config.get("tune_batch_size", False):
            from src.batch_size_finder import find_and_set_batch_size

            find_and_set_batch_size(trainer, light_mode, datamodule, config)
        trainer.validate(light_mode, datamodule=datamodule)
        logger.can_log_status = True  # Enable status logging for tracking
        trainer.fit(light_mode, datamodule=datamodule)

        best_ckpt_path = checkpoint_callback.best_model_path
        del light_mode
        import gc

        gc.collect()
        torch.cuda.empty_cache()

        light_mode = load_checkpoint(best_ckpt_path)
        logging.info("Starting test !")
        test_results = trainer.test(light_mode, datamodule=datamodule)
        test_metrics = test_results[0] if test_results else {}

        return {
            "config": config,
            "test_metrics": test_metrics,
        }

    except Exception as e:
        import traceback

        tb = traceback.format_exc()
        logger.summary["exception"] = str(e)
        logger.summary["trace"] = tb
        logger.summary["end_datetime"] = datetime.now().isoformat()
        logger.summary["status"] = "FAILED"
        write_summary_yaml(logger.summary_path, logger.summary)
        logging.exception(f"Error Caught: {e}")
        return


def benchmark_dataset(config: dict[str, Any]):
    """Retrieve a dataset before launching the full benchmark.

    Args:
        config : Config dictionnary

    Returns:
        Config and metrics or None if failed.

    """
    datamodule = retrieve_datamodule(config)
    turn_off_logs = False
    if os.getenv("IN_RAY_TASK") == "1":
        turn_off_logs = True

    return benchmark(config, datamodule, turn_off_logs=turn_off_logs)


def load_checkpoint(ckpt_path: str):
    """Load a module from the checkpoints path."""
    config = torch.load(ckpt_path)["hyper_parameters"]["config"]
    if config.get("use_pic", False):
        ckpt = torch.load(ckpt_path)
        renamed_dict = {}
        for key, value in ckpt["state_dict"].items():
            if "probs" in key and "tensor_parameter" in key:
                continue
            renamed_dict[key.replace("circuit.", "")] = value.clone()

        module = BenchPCImage(config)
        module.circuit.load_state_dict(renamed_dict, strict=False)
        return module
    else:
        return BenchPCImage.load_from_checkpoint(ckpt_path)
