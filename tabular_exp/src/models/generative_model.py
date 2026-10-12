from abc import ABC, abstractmethod

import torch
from torch import nn

from src.config_classes import CirkitConfig, TrainConfig
from src.dataset.dataset import DatasetInfo, TextDatasetInfo, UCIDatasetInfo


class GenModel(ABC, nn.Module):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def log_likelihood(self, x: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def sample(self, num_samples: int) -> torch.Tensor:
        pass


def get_model(config: TrainConfig, data_info: DatasetInfo) -> GenModel:
    match data_info:
        case UCIDatasetInfo():
            from src.models.tabpc import TabPC

            return TabPC(config.model, data_info)

        case TextDatasetInfo():
            from src.models.textpc import TextPC

            return TextPC(config.model, data_info)
