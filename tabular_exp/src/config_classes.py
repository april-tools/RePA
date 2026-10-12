from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import Annotated, Literal

import torch
import tyro
from cirkit.templates.region_graph.graph import RegionGraphJson
from dataclass_wizard import JSONWizard

from src.dataset.dataset import (
    ContinuousFeature,
    DatasetInfo,
    DiscreteFeature,
    TextDatasetInfo,
    UCIDatasetInfo,
)


## SCHEDULERS
@dataclass(frozen=True)
class NoSchedulerConfig(JSONWizard):
    class _(JSONWizard.Meta):
        tag = "none"


@dataclass(frozen=True)
class ReduceLROnPlateauConfig(JSONWizard):
    factor: float
    patience: int
    min_lr: float

    class _(JSONWizard.Meta):
        tag = "reduce-plateau"

    def key(self):
        return f"reduceplateau_factor={self.factor}_patience={self.patience}_minlr={self.min_lr}"

    def cmd(self):
        return f"scheduler:reduce-plateau --factor {self.factor} --patience {self.patience} --min-lr{self.min_lr}"


CLISchedulerConfig = (
    None | Annotated[ReduceLROnPlateauConfig, tyro.conf.subcommand("reduce-plateau")]
)

SchedulerConfig = ReduceLROnPlateauConfig | NoSchedulerConfig | None


## OPTIMIZERS
@dataclass(frozen=True)
class AdamConfig(JSONWizard):
    lr: float
    batch_acc: int

    class _(JSONWizard.Meta):
        tag = "adam"

    @property
    def key(self):
        return f"adam_lr={self.lr}_acc={self.batch_acc}"

    @property
    def cmd(self):
        return f"optim:adam --lr {self.lr} --batch_acc {self.batch_acc}"


AnnAdamConfig = Annotated[AdamConfig, tyro.conf.subcommand(name="adam")]


@dataclass(frozen=True)
class RAdamConfig(JSONWizard):
    lr: float
    batch_acc: int

    class _(JSONWizard.Meta):
        tag = "radam"

    @property
    def key(self):
        return f"radam_lr={self.lr}_acc={self.batch_acc}"

    @property
    def cmd(self):
        return f"optim:radam --lr {self.lr} --batch_acc {self.batch_acc}"


AnnRAdamConfig = Annotated[RAdamConfig, tyro.conf.subcommand(name="radam")]


@dataclass(frozen=True)
class EMConfig(JSONWizard):
    lr: float
    batch_acc: int

    class _(JSONWizard.Meta):
        tag = "em"

    @property
    def key(self):
        return f"em_lr={self.lr}_acc={self.batch_acc}"

    @property
    def cmd(self):
        return f"optim:em --lr {self.lr} --batch_acc {self.batch_acc}"


AnnEMConfig = Annotated[EMConfig, tyro.conf.subcommand(name="em")]

CLIOptimConfig = AnnAdamConfig | AnnRAdamConfig | AnnEMConfig
OptimConfig = AdamConfig | RAdamConfig | EMConfig


## MODELS
@dataclass(frozen=True)
class CirkitConfig(JSONWizard):
    layer_type: str
    region_graph: str
    share_parameters: Literal["none", "fold", "one", "homogeneous", "repa"] = "none"
    patch_size: int = 0
    sparsity: int = 0

    num_input_units: int | None = None
    num_sum_units: int | None = None
    # Convenience CLI-only alias used to define both input and sum unit to be equal.
    num_units: int | None = field(default=None, repr=False, compare=False)
    param_constraint: Literal["convex", "positive"] = "convex"

    rg_json: RegionGraphJson | None = field(
        default=None, hash=False
    )  # Exist to be populated when saving the circuit.
    disable_depth: int | None = None

    def __post_init__(self) -> None:
        if self.num_units is not None:
            if self.num_input_units is not None or self.num_sum_units is not None:
                raise ValueError(
                    "Use either --model.num-units or explicit "
                    "--model.num-input-units / --model.num-sum-units, not both."
                )

            object.__setattr__(self, "num_input_units", self.num_units)
            object.__setattr__(self, "num_sum_units", self.num_units)

        if self.num_input_units is None or self.num_sum_units is None:
            raise ValueError(
                "Provide either --model.num-units or both "
                "--model.num-input-units and --model.num-sum-units."
            )

        # Clear the alias so it does not matter later.
        object.__setattr__(self, "num_units", None)

    @property
    def key(self):
        return f"cirkit_sum={self.num_sum_units}_inp={self.num_input_units}_rg={self.region_graph}_lt={self.layer_type}_sharing={self.share_parameters}_depth={self.disable_depth}"

    @property
    def cmd(self):
        return f"--layer-type {self.layer_type} --region-graph {self.region_graph} --share-parameters {self.share_parameters} --num-input-units {self.num_input_units} --num-sum-units {self.num_sum_units} --"

    def get_frozen_config(self, rg_json: tuple[int]) -> CirkitConfig:
        return CirkitConfig(
            layer_type=self.layer_type,
            region_graph=self.region_graph,
            share_parameters=self.share_parameters,
            disable_depth=self.disable_depth,
            num_input_units=self.num_input_units,
            num_sum_units=self.num_sum_units,
            rg_json=rg_json,
            sparsity=self.sparsity,
            param_constraint=self.param_constraint,
            patch_size=self.patch_size,
        )


## TRAIN
@dataclass(frozen=True)
class TrainConfig(JSONWizard):
    model: CirkitConfig
    optim: OptimConfig

    dataset: str

    batch_size: int
    stopping_delta: float
    patience: int
    epochs: int

    scheduler: SchedulerConfig = None

    accelerator: Literal["auto", "cuda", "cpu"] = field(default="auto", hash=False)
    device: int | list[int] | None = field(default=None, hash=False)

    seed: int | None = None

    def __post_init__(self) -> None:
        accelerator = self.accelerator

        if accelerator == "auto":
            import torch

            accelerator = "cuda" if torch.cuda.is_available() else "cpu"

        if self.seed is None:
            object.__setattr__(self, "seed", secrets.randbelow(2**32))

        device = 1 if self.device is None else self.device

        object.__setattr__(self, "accelerator", accelerator)
        object.__setattr__(self, "device", device)

    class _(JSONWizard.Meta):
        tag_key = "type"

    @property
    def key(self):
        return f"ds={self.dataset}_{self.model.key}_{self.optim.key}_bs={self.batch_size}_delta={self.stopping_delta}_epoch={self.epochs}_h={hash(self)}"

    @property
    def cmd(self):
        return f"--dataset {self.dataset} --batch-size {self.batch_size} --stopping-delta {self.stopping_delta}\
        --patience {self.patience} --epochs {self.epochs} --seed {self.seed} --device {self.device} --accelerator\
        {self.accelerator} {prefix_args(self.model.cmd, 'model')} {prefix_args(self.optim.cmd, 'optim')} {prefix_args(self.scheduler.cmd, 'scheduler')} "


@dataclass(frozen=True)
class CLITrainConfig(TrainConfig):
    optim: CLIOptimConfig
    scheduler: CLISchedulerConfig = None


def prefix_args(cmd_str: str, prefix: str) -> str:
    prefixed = ""
    for args in cmd_str.split("--"):
        prefixed += " --" + prefix + "." + args
    return prefixed


torch.serialization.add_safe_globals(
    [
        TrainConfig,
        EMConfig,
        AdamConfig,
        RAdamConfig,
        CirkitConfig,
        DatasetInfo,
        ContinuousFeature,
        DiscreteFeature,
        UCIDatasetInfo,
        TextDatasetInfo,
        ReduceLROnPlateauConfig,
        NoSchedulerConfig,
    ]
)
