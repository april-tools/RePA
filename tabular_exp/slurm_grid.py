import itertools
import sys
from pathlib import Path
from typing import Any

import submitit
import yaml

from src.config_classes import TrainConfig
from src.train import ExpLauncher


def launch_slurm_grid(exp_path: Path):
    config = exp_path / "config.yaml"
    assert config.exists(), f"Config file not found for experiment: {config}"

    with config.open("r") as f:
        config = yaml.safe_load(f)

    all_confs = get_grid(config)
    print(len(all_confs))
    conf_list = [TrainConfig.from_dict(conf) for conf in all_confs]

    executor = submitit.AutoExecutor(folder="submitit_logs")

    executor.update_parameters(
        timeout_min=600,
        slurm_partition="Open-Research,ICF-Research",  # adapt to your cluster
        cpus_per_task=16,
        mem_gb=32,
        gpus_per_node=1,
        name="tab-share-grid",
        slurm_exclude="herman,crannog05",
        slurm_setup=[
            "echo '========== SLURM SETUP DEBUG =========='",
            "hostname",
            "date",
            "echo CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES",
            "which nvidia-smi || true",
            "nvidia-smi || true",
            "echo '======================================='",
        ],
    )

    executor.map_array(
        ExpLauncher(), conf_list, [exp_path for _ in range(len(conf_list))]
    )


def get_grid(raw_dict: dict[str, Any]) -> list[dict[str, Any]]:
    product_labels = []
    product_element = []

    for key, values in raw_dict.items():
        if not isinstance(values, list):
            values = [values]
        updated_values = []
        for child in values:
            if isinstance(child, dict):
                updated_values += list(get_grid(child))
                # this should convert each dict with list of arguments as a list of fully
                # instantiated dict (aka ready for dataclass init)
            else:
                updated_values.append(child)
        product_element.append(updated_values)
        product_labels.append(key)

    all_conf_lst = list(itertools.product(*product_element))
    return [dict(zip(product_labels, conf)) for conf in all_conf_lst]


if __name__ == "__main__":
    exp = Path(sys.argv[1])
    launch_slurm_grid(exp)
