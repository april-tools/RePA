from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, TensorDataset

from src.preprocessors.compose import Compose


@dataclass(frozen=True)
class ContinuousFeature:
    pass


@dataclass(frozen=True)
class DiscreteFeature:
    num_categories: int


@dataclass(frozen=True)
class DatasetInfo:
    num_features: int
    feature_order: list[str | int]


@dataclass(frozen=True)
class TextDatasetInfo(DatasetInfo):
    num_categories: int


@dataclass(frozen=True)
class UCIDatasetInfo(DatasetInfo):
    feature_info: dict[int | str, DiscreteFeature | ContinuousFeature]
    hclt_data: torch.Tensor | None = None


def tensor_random_split(tensor, ratios: list[float]):
    assert sum(ratios) == 1, "Splits should sum to one"

    num_el = len(tensor)
    torch.randperm(num_el)

    splits = []
    start_idx = 0
    for i, split_ratio in enumerate(ratios):
        end_idx = start_idx + int(split_ratio * num_el)
        if i == len(ratios) - 1:
            splits.append(tensor[start_idx:])
        else:
            splits.append(tensor[start_idx:end_idx])
        start_idx = end_idx
    return splits


def get_datamodule(config: "TrainConfig"):

    match config.dataset:
        case "text8":
            from src.dataset.text8 import Text8DataModule

            datamodule = Text8DataModule(
                config.dataset, "./data_tabpc", batch_size=config.batch_size
            )

        case (
            "adult" | "beijing" | "default" | "diabetes" | "magic" | "new" | "shoppers"
        ):
            from src.preprocessors.categorical_encoder import CategoricalEncoder
            from src.preprocessors.compose import Compose
            from src.preprocessors.inflated_handler import InflatedValueHandler
            from src.preprocessors.legacy_dequantization import LegacyDequantization
            from src.preprocessors.quantile_normalizer import QuantileNormalizer
            from src.preprocessors.to_tensor import ToTensor
            from src.preprocessors.type_conversion import TypeConversion

            preprocessor = Compose(
                [
                    TypeConversion(cat_max_states=50),
                    InflatedValueHandler(),
                    LegacyDequantization(),
                    QuantileNormalizer(),
                    CategoricalEncoder(),
                    ToTensor(),
                ]
            )
            datamodule = UCIDataModule(
                config.dataset,
                "./data_tabpc",
                transform=preprocessor,
                batch_size=config.batch_size,
            )
    return datamodule


class UCIDataModule(LightningDataModule):
    def __init__(self, name: str, root_dir: str, transform: Compose, batch_size: int):
        super().__init__()
        self.name = name
        self.batch_size = batch_size
        self.data_dir = Path(root_dir) / name

        self.train_df_path = self.data_dir / "train.csv"
        assert self.train_df_path.exists(), f"Missing train data csv for {self.name}"

        self.test_df_path = self.data_dir / "test.csv"
        assert self.test_df_path.exists(), f"Missing test data csv for {self.name}"

        self.transform = transform

    def load_df(self, stage: Literal["train", "test"]) -> pd.DataFrame:
        if stage == "train":
            return pd.read_csv(self.train_df_path)
        elif stage == "test":
            return pd.read_csv(self.test_df_path)

    def setup(self, stage: str):
        train_df = self.load_df("train")
        self.transform.fit(train_df)
        full = self.transform.transform(train_df)
        assert isinstance(full, torch.Tensor), (
            "Preprocessor's output should be a torch Tensor"
        )
        train, val = tensor_random_split(full, ratios=[0.9, 0.1])
        self.train_ds, self.val_ds = TensorDataset(train), TensorDataset(val)

        self.test_ds = TensorDataset(self.transform.transform(self.load_df("test")))

        self.data_info = UCIDatasetInfo(
            num_features=full.shape[1],
            feature_info=self.transform._preprocessors[-2].get_feature_info(),
            feature_order=self.transform._preprocessors[-2].all_cols_,
            hclt_data=torch.nan_to_num(full, nan=0.0),
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds, batch_size=self.batch_size, drop_last=True, shuffle=True
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds, batch_size=self.batch_size, drop_last=False, shuffle=False
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_ds, batch_size=self.batch_size, drop_last=False, shuffle=False
        )
