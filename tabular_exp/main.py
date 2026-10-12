import logging
from pathlib import Path

import tyro
from rich.logging import RichHandler

from src.config_classes import CLITrainConfig, TrainConfig

if __name__ == "__main__":
    config = tyro.cli(CLITrainConfig)
    config = TrainConfig(**config.__dict__)
    logging.basicConfig(level=logging.INFO, handlers=[RichHandler()])
    from src.train import ExpLauncher

    ExpLauncher()(config, Path("./experiments"))
