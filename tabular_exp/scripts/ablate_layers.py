import logging
import sys
from dataclasses import replace
from pathlib import Path

import tyro
from rich.logging import RichHandler

sys.path.append(".")
from src.config_classes import CLITrainConfig, TrainConfig
from src.train import ExpLauncher


def eval_ablate(train_config: TrainConfig):
    # launch_full_exp
    exp = ExpLauncher()
    ablate_path = Path("experiments/ablate/")
    exp(train_config, ablate_path)
    for depth, layer in enumerate(reversed(exp.train_module.model.circuit.layers)):
        new_circ_conf = replace(
            exp.train_module.model.get_frozen_config(), disable_depth=depth
        )
        new_conf = replace(train_config, model=new_circ_conf)
        new_exp = ExpLauncher()
        new_exp(new_conf, ablate_path)


if __name__ == "__main__":
    config = tyro.cli(CLITrainConfig)
    config = TrainConfig(**config.__dict__)
    logging.basicConfig(level=logging.INFO, handlers=[RichHandler()])

    eval_ablate(config)
