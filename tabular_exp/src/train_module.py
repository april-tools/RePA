from dataclasses import replace

import numpy as np
import torch
from lightning import LightningModule
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.config_classes import (
    AdamConfig,
    EMConfig,
    NoSchedulerConfig,
    RAdamConfig,
    ReduceLROnPlateauConfig,
    TrainConfig,
)
from src.dataset.dataset import DatasetInfo
from src.models.generative_model import get_model


class TrainGenModel(LightningModule):
    def __init__(self, train_config: TrainConfig, data_info: DatasetInfo):
        super().__init__()
        self.train_config = train_config
        self.data_info = data_info
        self.model = get_model(self.train_config, self.data_info)

        train_config_to_save = replace(
            self.train_config, model=self.model.get_frozen_config()
        )
        if hasattr(self.data_info, "hclt_data"):
            data_info_to_save = replace(self.data_info, hclt_data=None)
        else:
            data_info_to_save = self.data_info
        self.save_hyperparameters(
            {"train_config": train_config_to_save, "data_info": data_info_to_save}
        )

    def configure_optimizers(self):
        match self.train_config.optim:
            case AdamConfig(lr=lr):
                optim = torch.optim.Adam(self.model.parameters(), lr=lr)
            case RAdamConfig(lr=lr):
                optim = torch.optim.RAdam(self.model.parameters(), lr=lr)
            case EMConfig(lr=lr):
                raise NotImplementedError("EM is not implemented yet")
            case _:
                raise NotImplementedError(
                    f"No implementation for optimizer: {self.train_config.optim}"
                )

        match self.train_config.scheduler:
            case ReduceLROnPlateauConfig(
                patience=patience, min_lr=min_lr, factor=factor
            ):
                scheduler = ReduceLROnPlateau(
                    optimizer=optim,
                    mode="min",
                    factor=factor,
                    patience=patience,
                    min_lr=min_lr,
                )
            case None | "None" | NoSchedulerConfig():
                scheduler = None
            case _:
                raise NotImplementedError(
                    f"No implementation for scheduler: {self.train_config.scheduler} of type {type(self.train_config.scheduler)}"
                )
        if scheduler is not None:
            return [optim], [
                {"scheduler": scheduler, "interval": "epoch", "monitor": "val_loss"}
            ]
        else:
            return optim

    def get_bpd(self, lls: torch.Tensor) -> float:
        return -lls.mean() / (np.log(2) * self.data_info.num_features)

    def forward(self, batch):
        return self.model.log_likelihood(batch[0])

    def on_train_start(self) -> None:
        if self.logger is not None:
            self.logger.log_hyperparams(
                {"num_shared_layers": self.model.num_shared_layers}
            )

    def training_step(self, batch, batch_idx):
        lls = self.forward(batch)
        loss = -lls.sum()

        self.log("train_bpd", self.get_bpd(lls))
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        lls = self.forward(batch)
        loss = -lls.sum()

        self.log("val_bpd", self.get_bpd(lls))
        self.log("val_loss", loss)
        return loss

    def test_step(self, batch, batch_idx):
        lls = self.forward(batch)
        loss = -lls.sum()

        self.log("test_bpd", self.get_bpd(lls))
        self.log("test_loss", loss)
        return loss
