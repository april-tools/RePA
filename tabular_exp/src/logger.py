import os
import socket
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import git
import numpy as np
import pandas as pd
import torch
import yaml
from lightning.pytorch.loggers import CSVLogger


def write_yaml(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(data, f)


def get_gpu_info():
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
    def __init__(
        self,
        exp_dir: Path,
        name: str,
        exp_hash: int,
        prefix: str = "",
        flush_logs_every_n_steps: int = 100,
    ):
        """Local CSV logger conforming to PC Benchmark reporting

        Args:
            save_dir (str): Base directory for the experiment.
            name (str): Name (or key) for this specific configuration.
            prefix (str):  A string to put at the beginning of metric keys.
            flush_logs_every_n_steps (int):  How often to flush logs to disk (defaults to every 100 steps).
        """
        save_dir = exp_dir / "runs"
        super().__init__(
            save_dir=save_dir,
            name=name,
            version="",
            prefix=prefix,
            flush_logs_every_n_steps=flush_logs_every_n_steps,
        )
        self.dict_buffer: dict[str, dict[str, Any]] = dict()
        self.exp_dir = exp_dir
        self.can_log_status = False
        self.summary_path = Path(self.log_dir) / "summary.yaml"
        self.start_time = datetime.now()
        if not self.summary_path.exists():
            # Initial record of experiment metadata
            repo = git.Repo(search_parent_directories=True)
            self.summary = {
                "hostname": socket.gethostname(),
                "python_version": sys.version.replace("\n", " "),
                "command": " ".join(sys.argv),
                "start_datetime": self.start_time.isoformat(),
                "gpu": get_gpu_info(),
                "train_status": "RUNNING",
                "sample_status": "PENDING",
                "performance_status": "PENDING",
                "git": {
                    "branch": repo.active_branch.name,
                    "commit_hash": repo.head.object.hexsha,
                },
                "hash": exp_hash,
                "task_id": os.environ.get("SLURM_ARRAY_TASK_ID", None),
            }
            del repo

        else:
            with self.summary_path.open("rb") as f:
                self.summary = yaml.safe_load(f)

        self.flush_summary()

    def flush_summary(self):
        write_yaml(self.summary_path, self.summary)

    @property
    def sample_dir(self) -> Path:
        save_sample_dir = Path(self.log_dir) / "samples"

        save_sample_dir.mkdir(exist_ok=True, parents=True)
        return save_sample_dir

    def get_csv_path(self, csv_name):
        return Path(self.log_dir) / csv_name

    def log_dict(self, dictionnary: dict, name: str):
        if name in self.dict_buffer:
            self.dict_buffer[name].update(dictionnary)
        else:
            self.dict_buffer[name] = dictionnary
        data = pd.DataFrame([self.dict_buffer[name]])
        data.to_csv(self.get_csv_path(f"{name}.csv"))

    def log_df(self, df: pd.DataFrame, name: str):
        df.to_csv(self.get_csv_path(f"{name}.csv"))

    def log_ndarray(self, array: np.ndarray, name: str):
        np.savetxt(self.get_csv_path(f"{name}.csv"), array, delimiter=",")

    def finalize(self, status: str):
        """Called by Lightning on success or interruption."""

        # Only write the status if we have trained the model
        # This avoid writing the status when running the init time validation loop
        if self.can_log_status:
            self.summary["end_datetime"] = datetime.now().isoformat()

            if status == "success":
                self.summary["train_status"] = "SUCCESS"
            else:
                # lightning reports ANY interruption as "failed"
                self.summary["train_status"] = "FAILED"

            write_yaml(self.summary_path, self.summary)

        super().finalize(status)
