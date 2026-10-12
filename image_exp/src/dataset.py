"""Dataset classes for CelebA, ImageNet32/64, SVHN and MNIST."""

import logging
import os
from collections.abc import Callable
from typing import Any

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import DATASET_ROOT


class PTDataset(Dataset):
    """Bass class for dataset in "*.pt" files.

    Attributes:
        transform: Transform applied to the data

    """

    def __init__(
        self,
        pt_path: str,
        colour_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        resolution: int = 64,
    ):
        """Initialize the dataset.

        Args:
            pt_path: Path to the *.pt file
            colour_transform: Optionnal color space transform object
            resolution: Size of one side of the image assuming square images.

        """
        data = torch.load(pt_path, mmap=True)
        if isinstance(data, dict):
            self.images = data["image"].view(
                -1, 3, resolution, resolution
            )  # (N,H,W,C) uint8 or (N,C,H,W)
        else:
            self.images = data.view(-1, 3, resolution, resolution)
        transforms_list = [
            transforms.Lambda(lambda x: x.long()),
        ]

        if colour_transform is not None:
            transforms_list.append(colour_transform)
        self.transform = transforms.Compose(transforms_list)

    def __len__(self) -> int:
        """Return the number of images.

        Returns:
            Number of images

        """
        return len(self.images)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Retrieve a given image from the dataset.

        Args:
            idx: Image number

        Returns:
            Image tensor post transformation

        """
        img = self.images[idx]
        if self.transform:
            img = self.transform(img)  # apply your pipeline

        return img


class CelebA(LightningDataModule):
    """CelebA datamodule to be used with lightning trainer.

    Attributes:
        data_dir: Root directory for datasets (usually "./datasets")
        batch_size: Batch size for training dataloader
        val_batch_size: Batch size for validation and test
        transform: Transform applied on the data

    """

    def __init__(self, data_dir: str, batch_size: int = 32, colour_transform=None):
        """Initialize the datamodule.

        Args:
            data_dir: Root folder for datasets
            batch_size: Train, val and test batch size
            colour_transform : Optional colorspace transform

        """
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.val_batch_size = batch_size  # have both for the automatic batch size tuner
        self.dataset_dir = os.path.join(data_dir, "celeba")

        self.colour_transform = colour_transform

    def setup(self, stage: str):
        """Setup the different data splits."""
        self.celeba_test = PTDataset(
            os.path.join(self.dataset_dir, "celeba_test.pt"), self.colour_transform
        )
        self.celeba_train = PTDataset(
            os.path.join(self.dataset_dir, "celeba_train.pt"),
            self.colour_transform,
        )
        self.celeba_val = PTDataset(
            os.path.join(self.dataset_dir, "celeba_valid.pt"), self.colour_transform
        )
        logging.info(
            f"Train samples: {len(self.celeba_train)}, Val samples: {len(self.celeba_val)}, Test samples: {len(self.celeba_test)}"
        )

    def train_dataloader(self):
        """Return train dataloader.

        Returns:
            Train dataloader

        """
        return DataLoader(
            self.celeba_train,
            batch_size=self.batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=3,
            drop_last=True,
        )

    def val_dataloader(self):
        """Return validation dataloader.

        Returns:
            Validation dataloader

        """
        return DataLoader(
            self.celeba_val,
            batch_size=self.val_batch_size,
            pin_memory=True,
            num_workers=3,
        )

    def test_dataloader(self):
        """Return test dataloader.

        Returns:
            Test dataloader

        """
        return DataLoader(
            self.celeba_test,
            batch_size=self.val_batch_size,
            pin_memory=True,
            num_workers=3,
        )


class ImageNet(LightningDataModule):
    """Imagenet datamodule to be used with lightning trainer.

    Support 32 and 64 resolutions
    Attributes:
        data_dir: Root directory for datasets (usually "./datasets")
        batch_size: Batch size for training dataloader
        val_batch_size: Batch size for validation and test
        resolution: Image resolution to use
        transform: Transform applied on the data
    """

    def __init__(
        self,
        data_dir: str,
        batch_size: int = 32,
        colour_transform=None,
        resolution: int = 64,
    ):
        """Initialize the datamodule.

        Args:
            data_dir: Root folder for datasets
            batch_size: Train, val and test batch size
            colour_transform : Optional colorspace transform
            resolution : Image resolution (32 or 64)

        """
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.val_batch_size = batch_size  # have both for the automatic batch size tuner
        self.dataset_dir = os.path.join(data_dir, "imagenet")
        self.colour_transform = colour_transform
        self.resolution = resolution
        self.base_filename = f"imagenet{self.resolution}"

    def get_filename(self) -> tuple[str, str]:
        """Retrieve file name for resolution.

        Returns:
            Train file name, test file name

        """
        train_name = f"{self.base_filename}_train"
        test_name = f"{self.base_filename}_val"
        return f"{train_name}.pt", f"{test_name}.pt"

    def setup(self, stage: str):
        """Setup the different data splits."""
        train_name, test_name = self.get_filename()
        imnet_full = PTDataset(
            os.path.join(self.dataset_dir, train_name),
            self.colour_transform,
            resolution=self.resolution,
        )

        proportion_train = 0.75 if self.resolution == 32 else 0.95

        train_num = int(
            len(imnet_full) * proportion_train
        )  # keep appx 50,000 element for validation
        val_num = int(len(imnet_full) - train_num)

        self.imnet_train, self.imnet_val = torch.utils.data.random_split(
            imnet_full, [train_num, val_num], torch.Generator().manual_seed(42)
        )
        self.imnet_test = PTDataset(
            os.path.join(self.dataset_dir, test_name),
            self.colour_transform,
            resolution=self.resolution,
        )
        logging.info(
            f"Train samples: {len(self.imnet_train)}, Val samples: {len(self.imnet_val)}, Test samples: {len(self.imnet_test)}"
        )

    def train_dataloader(self):
        """Return train dataloader.

        Returns:
            Train dataloader

        """
        return DataLoader(
            self.imnet_train,
            batch_size=self.batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=3,
            drop_last=True,
        )

    def val_dataloader(self):
        """Return validation dataloader.

        Returns:
            Validation dataloader

        """
        return DataLoader(
            self.imnet_val,
            batch_size=self.val_batch_size,
            pin_memory=True,
            num_workers=3,
        )

    def test_dataloader(self):
        """Return test dataloader.

        Returns:
            Test dataloader

        """
        return DataLoader(
            self.imnet_test,
            batch_size=self.val_batch_size,
            pin_memory=True,
            num_workers=3,
        )


def retrieve_datamodule(config: dict[str, Any]) -> LightningDataModule | None:
    """Return the datamodule that match the config.

    It also updates a few arguments in the config like image size and channel
    Args:
        config : Run configuration

    Returns:
        Lightning datamodule

    """
    if config["dataset"] == "celeba":
        datamodule = load_celebA(config)
    elif config["dataset"] == "imagenet" or config["dataset"] == "imagenet64":
        datamodule = load_imagenet(config)
    elif config["dataset"] == "imagenet32":
        datamodule = load_imagenet32(config)
    else:
        logging.info(f"Error: no dataset named {config['dataset']}")
        return
    return datamodule


def get_transform(
    config: dict[str, Any],
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Retrieve the color transform from the configuration.

    Args:
        config: The run's config dict

    Returns:
        An optionnal transform function

    """
    from src.colours import Rgb2GenT

    colour_transform = config.get("colour_transform")
    if colour_transform == "ycc_lossless":
        return Rgb2GenT()
    return None


def load_celebA(config: dict[str, Any]) -> LightningDataModule:
    """Load the CelebA datamodule."""
    batch_size = config.get("batch_size", 64)
    config.update(
        {
            "image_size": (64, 64),
            "channel": 3,
        }
    )

    return CelebA(DATASET_ROOT, batch_size, get_transform(config))


def load_imagenet(config: dict[str, Any]) -> LightningDataModule:
    """Load the ImageNet64 datamodule."""
    batch_size = config.get("batch_size", 64)
    config.update(
        {
            "image_size": (64, 64),
            "channel": 3,
        }
    )

    return ImageNet(
        DATASET_ROOT,
        batch_size,
        get_transform(config),
    )


def load_imagenet32(config):
    """Load the ImageNet32 datamodule."""
    batch_size = config.get("batch_size", 64)
    config.update(
        {
            "image_size": (32, 32),
            "channel": 3,
        }
    )

    return ImageNet(
        DATASET_ROOT,
        batch_size,
        get_transform(config),
        resolution=32,
    )
