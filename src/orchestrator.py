"""Launch, checks and clean experiments."""

import glob
import itertools
import os
import shutil
from typing import Any

import click
import yaml


def check_statuses(path_to_exp: str):
    """Check the status of all the run in the experiment.

    Args:
        path_to_exp: Path to the experiment directory

    """
    hp = load_experiment(path_to_exp)
    num_exp = len(hp)
    running = 0
    correct_run = 0
    failed_run = 0
    failed_dict = []
    for summary in glob.glob(
        os.path.join(path_to_exp, "runs", "*", "version_*", "summary.yaml")
    ):
        with open(summary) as f:
            summary_file = yaml.safe_load(f)

            if summary_file["status"] == "RUNNING":
                running += 1
            elif summary_file["status"] == "FAILED":
                failed_run += 1
                failure = {
                    "path": summary,
                }

                if "exception" in summary_file:
                    failure["exception"] = summary_file["exception"]
                else:
                    failure["exception"] = "Unkown"
                failed_dict.append(failure)
            elif summary_file["status"] == "SUCCESS":
                correct_run += 1
    total = correct_run + running + failed_run
    click.echo(
        click.style(f"Succeed: {correct_run}", fg="green")
        + ", "
        + click.style(f"Running: {running}", fg="cyan")
        + ", "
        + click.style(f" Failed: {failed_run}", fg="red")
    )
    click.secho(f"Status: {total} / {num_exp} ({total / num_exp * 100}%)", bold=True)

    click.echo("==== Failed Experiments ====\n")
    for exp in failed_dict:
        click.echo(f"Experiment path: {exp['path']}")
        click.echo(f"Exception: {exp['exception']}\n")


def find_rerun(
    path_to_exp: str, missing: bool = True, failed: bool = True
) -> list[dict[str, Any]]:
    """Find experiment that are either missing or failed to rerun them.

    Args:
        path_to_exp: Path of the experiment directory
        missing: Wether to search for missing experiments
        failed: Wether to search for failed experiments

    Returns:
        List of configuration that needs to be rerun

    """
    click.echo("==== Command to Run ====")

    config_to_rerun = []
    if missing:
        for config in load_experiment(path_to_exp):
            key = get_config_key(**config)
            exp = glob.glob(os.path.join(path_to_exp, "runs", key, "version_*"))
            if len(exp) == 0:
                click.echo(config)
                config_to_rerun.append(config)

    if failed:
        for summary in glob.glob(
            os.path.join(path_to_exp, "runs", "*", "version_*", "summary.yaml")
        ):
            with open(summary) as f:
                summary_file = yaml.safe_load(f)
                if summary_file["status"] == "FAILED":
                    click.echo(summary_file["command"])

    return config_to_rerun


def clean_versions(path_to_exp: str, remove_running: bool = False):
    """Remove failed runs and reorder the version accordingly.

    Args:
        path_to_exp: directory of the experiment to clean
        remove_running: Wether to also remove experiment with a running status.

    """
    click.echo("==== Cleaning Experiment Versions ====")
    for exp in glob.glob(
        os.path.join(
            path_to_exp,
            "runs",
            "*",
        )
    ):
        exp_still_running = False  # Avoid modifying experiments still running
        orig_versions = glob.glob(os.path.join(exp, "version_*"))

        # Removing Failed Version
        for ver in orig_versions:
            summary = os.path.join(ver, "summary.yaml")
            if not os.path.exists(summary):
                click.echo(f"No summary for {ver}!")
                if click.confirm("Delete version ?"):
                    shutil.rmtree(ver)
            with open(summary) as f:
                summary_file = yaml.safe_load(f)
                if summary_file["status"] == "FAILED":
                    shutil.rmtree(ver)
                elif summary_file["status"] == "RUNNING":
                    if not remove_running:
                        exp_still_running = True
                    else:
                        shutil.rmtree(ver)

        # Reindex versions
        if exp_still_running:
            click.echo(f"Some experiment are still running for {exp}")
            continue
        versions = glob.glob(os.path.join(exp, "version_*"))
        versions = sorted(versions, key=lambda x: int(x.split("_")[-1]))
        for v in versions:
            shutil.move(v, f"{v}_old")
        for idx, v in enumerate(versions):
            shutil.move(f"{v}_old", os.path.join(exp, f"version_{idx}"))

        if len(orig_versions) != len(versions):
            click.echo(f"Found {len(orig_versions)} versions for {exp}")
            click.echo(f"Kept {len(versions)} versions for {exp}")
            click.echo(f"Remaining versions: {versions}")


def get_config_key(
    circuit_type: str,
    kernel_size: tuple[int, int] | None = None,
    *,
    image_size: tuple[int, int] | None = None,
    **kwargs,
) -> str:
    """Create a key to summarize the config.

    Args:
        circuit_type: Type of the circuit ("full","patch", "recurse")
        kernel_size: Size of the patches
        image_size: Image size
        **kwargs: Other arguments from the config dictionnary

    Returns:
        A key

    """
    name = f"{circuit_type}"
    for key, item in kwargs.items():
        if (
            key == "experiment_path"
            or key == "data"
            or key == "clt_tree"
            or key == "channel"
            or key == "path_trees"
        ):
            continue
        elif key == "patch_ckpt":
            item = item.removesuffix("/version_0/checkpoints/")
            item = item.split("/")[-1]
        elif key == "recurse_chain":
            name += "-".join([str(k[0]) for k in item])
        elif key == "scheduler":
            for k, _i in item.items():
                name += f"+{k}"
        elif isinstance(item, bool) and item:
            name += f"+{key}"
        elif isinstance(item, (list, tuple)):
            item = "x".join(str(i) for i in item)
            name += f"+{item}"
        else:
            name += f"+{item}"

    if kernel_size is not None:
        item = "x".join(str(i) for i in kernel_size)
        name += f"+{item}"
    return name


def load_experiment_config(exp_dir: str) -> dict[str, Any]:
    """Load and return the experiment config yaml.

    Args:
        exp_dir: path to experiment's root

    Returns:
        Hyperparameter space dictionnary

    """
    config_grid = os.path.join(exp_dir, "config_grid.yaml")
    with open(config_grid) as yaml_conf:
        explore_grid = yaml.safe_load(yaml_conf)
    explore_grid.update({"experiment_path": [exp_dir]})
    return explore_grid


def load_experiment(exp_dir: str) -> list[dict[str, Any]]:
    """Load all experiments in the hyperparameter space.

    Args:
        exp_dir: path to experiment's root

    Returns:
        A list of configuration for each run

    """
    explore_grid = load_experiment_config(exp_dir)
    keys, values = zip(*explore_grid.items(), strict=True)
    explore_list = [dict(zip(keys, v, strict=True)) for v in itertools.product(*values)]

    return explore_list
