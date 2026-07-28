"""CLI entrypoint."""

import json
import logging
import os

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import shlex

import click
from rich.logging import RichHandler


def rich_logger(level="INFO"):
    """Prepare python logging for rich print."""
    logging.basicConfig(
        level=level, handlers=[RichHandler()], format="%(message)s", datefmt="[%X]"
    )


@click.group
def cli():
    """CLI entrypoint."""
    pass


@cli.command()
@click.option(
    "-S",
    "--slurm",
    type=bool,
    is_flag=True,
)
@click.option("-e", "--experiment", type=str, required=True)
@click.option("-g", "--gpus", type=int, default=None)
def start_experiment(slurm: bool, experiment: str, gpus: int | None):
    """Start an experiment on a config grid.

    Args:
        slurm: Wether the experiment runs on a SLURM cluster
        experiment: Path to experiment's root
        gpus: Number of available GPUs

    """
    from src.orchestrator import get_config_key, load_experiment

    explore_list = load_experiment(experiment)
    if gpus is not None:
        from src.orchestrator import find_rerun

        if click.confirm("Only run missing ?"):
            explore_list = find_rerun(experiment, missing=True, failed=False)

        import logging

        import ray

        from src.benchmark_logic import benchmark_dataset

        logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(
            logging.FATAL
        )

        os.environ["IN_RAY_TASK"] = "1"

        ray.init(num_gpus=gpus, _temp_dir=os.getenv("RAY_TMPDIR"))
        benchmark_dataset_remote = ray.remote(num_gpus=1, max_retries=0)(
            benchmark_dataset
        )
        futures = [benchmark_dataset_remote.remote(config) for config in explore_list]
        results = ray.get(futures)

        for result in results:
            config = result["config"]
            metrics = result["test_metrics"]
            click.echo(f"✅ Config: {config}")
            for key, value in metrics.items():
                click.echo(f"   {key}: {value:.4f}")
            click.echo("-" * 40)

    else:
        for config in explore_list:
            config.update({"experiment_path": experiment})
            if slurm:
                from src.slurm import get_gpu_job_slurm

                exp_name = experiment.removesuffix("/").split("/")[-1]
                job = get_gpu_job_slurm(exp_name + "___" + get_config_key(**config))
                config_json = json.dumps(config)
                safe_config = shlex.quote(config_json)
                job.add_cmd(f"srun python cli.py run-exp --config {safe_config}")
                job.sbatch()
            else:
                from src.benchmark_logic import benchmark_dataset

                benchmark_dataset(config)


@cli.command()
@click.option("-e", "--experiment", type=str, required=True)
@click.option("-S", "--slurm", is_flag=True)
@click.option("-g", "--use_gpu", is_flag=True)
def test_sampling(experiment: str, slurm: bool, use_gpu: bool):
    """Test sampling for all completed runs in experiment.

    Args:
        experiment: Path to experiment's root
        slurm: Wether running on a SLURM cluster
        use_gpu: Wether sampling can use GPU

    """
    if slurm:
        from src.slurm import get_gpu_job_slurm

        job = get_gpu_job_slurm(f"sampling_{experiment.split('/')[-1]}")
        job.add_cmd(
            f"srun python cli.py test-sampling --experiment {experiment} --use_gpu"
        )
        job.sbatch()
    else:
        from src.benchmark_sampling import bench_sampling_experiment

        bench_sampling_experiment(experiment, use_gpu)


@cli.command()
@click.option("-e", "--experiment", type=str, required=True)
def test_speed(experiment: str):
    """Test efficiency of all completed runs in an experiment.

    Args:
        experiment: Path to experiment's root

    """
    from src.benchmark_speed import bench_speed_experiment

    bench_speed_experiment(experiment)


@cli.command()
@click.option("-e", "--experiment", type=str, required=True)
def trim_ckpt(experiment: str):
    """Remove unecessary data from completed runs' checkpoints in the experiment.

    Args:
        experiment: Path to experiment's root

    """
    import glob

    import torch

    experiments = os.listdir(os.path.join(experiment, "runs"))

    # for each run, load model and generate samples (either cpu or gpu)
    for exp in experiments:
        checkpoints = glob.glob(
            os.path.join(experiment, "runs", exp, "version_*", "checkpoints", "*.ckpt")
        )
        if len(checkpoints) == 0:
            logging.info("No checkpoints")
        elif checkpoints[0].split("/")[-1] == "trimmed.ckpt":
            logging.info("Already Trimmed")
        else:
            ckpt = torch.load(checkpoints[0], map_location="cpu")

            for key in ["loops", "callbacks", "optimizer_states", "lr_schedulers"]:
                ckpt.pop(key, None)

            trimmed_path = os.path.dirname(checkpoints[0])
            torch.save(ckpt, os.path.join(trimmed_path, "trimmed.ckpt"))
            os.remove(checkpoints[0])


@cli.command()
@click.option("-e", "--experiment", type=str, required=True)
@click.option("-o", "--output", type=str, required=True)
def get_script(experiment: str, output: str):
    """Create a script to launch the experiment on Kubernetes.

    Args:
        experiment: Path to experiment's root
        output: Path to write the script

    """
    from src.kubernetes import create_bash_script

    create_bash_script(experiment=experiment, destination=output)


@cli.command()
@click.option(
    "-c",
    "--config",
    type=str,
    required=True,
)
def run_exp(config: str):
    """Run a single run.

    Args:
        config: Dictionnary as a JSON string

    """
    from src.benchmark_logic import benchmark_dataset

    config = json.loads(config)
    benchmark_dataset(config)
    print("=== Task ended successfuly ===")


@cli.command()
@click.option("-k", "--kernels", type=str)
@click.option("-p", "--path", type=str)
@click.option("-d", "--datasets", type=str)
def gen_tree(kernels: str, path: str, datasets: str):
    """Pregenerate CLT trees.

    Args:
        kernels : All patches sizes for which we need to compute a CLT.
            Format: "[[2,2],[4,4],...]"
        path : Path to store the computed CLTs as predecessor lists
        datasets : Dataset name

    """
    from src.hclt import pregenerate_trees

    kernels = eval(kernels)
    pregenerate_trees(datasets, path, kernels)


@cli.command()
@click.option("-m", "--ckpt-path", type=str)
@click.option("-p", "--path", type=str)
@click.option("-d", "--datasets", type=str)
@click.option("-k", "--kernels", type=str)
def gen_tree_patch(ckpt_path: str, path: str, datasets: str, kernels: str):
    """Pregenerate CLT trees from the output of an existing model.

    Args:
        ckpt_path: Patch to module checkpoint
        kernels : All patches sizes for which we need to compute a CLT.
            Format: "[[2,2],[4,4],...]"
        path : Path to store the computed CLTs as predecessor lists
        datasets : Dataset name

    """
    from src.hclt import pregenerate_patch_trees

    kernels = eval(kernels)
    pregenerate_patch_trees(datasets, path, ckpt_path, kernels)


@cli.command()
@click.option("-e", "--experiment", type=str, required=True)
@click.option("-i", "--index-map", type=str, required=False)
def run_exp_kube(experiment: str, index_map: str):
    """Run an experiment on Kubernetes.

    Args:
        experiment: Path to the experiment's root
        index_map: Optionnal map from Kubernetes grid job id to
            a specific configuration id.
            Useful when running only missing runs

    """
    from src.orchestrator import load_experiment

    job_index = int(os.environ.get("JOB_COMPLETION_INDEX", 0))
    if index_map:
        index_map_lst: list[int] = eval(index_map)
        job_index = index_map_lst[job_index]
    explore_list = load_experiment(experiment)

    from src.benchmark_logic import benchmark_dataset

    benchmark_dataset(explore_list[job_index])
    print("=== Task ended successfuly ===")


@cli.command()
@click.option("-e", "--experiment", type=str, required=True)
@click.option("-f", "--failed", is_flag=True)
@click.option("-m", "--missing", is_flag=True)
@click.option("-k", "--kubernetes", is_flag=True)
@click.option("-o", "--output", type=str, required=False)
def check_exp(
    experiment: str, failed: bool, missing: bool, kubernetes: bool, output: str
):
    """Control the status of each runs in an experiment, can launch missing or failed runs.

    Args:
        experiment: Path to experiment's root
        failed: Wether to look for failed runs
        missing: Wether to look for missing runs
        kubernetes: Wether the experiment is on Kubernetes
            Only useful when seeking failed/missing runs.
        output: Path to output script if re-running missing/failed runs on Kubernetes

    """
    from src.orchestrator import check_statuses, find_rerun, get_config_key

    check_statuses(experiment)
    if failed or missing:
        to_rerun = find_rerun(experiment, failed=failed, missing=missing)

        click.echo(f"Found {len(to_rerun)} experiments.")
        if not kubernetes and click.confirm("Do you want to run them as Slurm?"):
            for config in to_rerun:
                from src.slurm import get_gpu_job_slurm

                exp_name = experiment.removesuffix("/").split("/")[-1]
                job = get_gpu_job_slurm(exp_name + "___" + get_config_key(**config))
                config_json = json.dumps(config)
                safe_config = shlex.quote(config_json)
                job.add_cmd(f"srun python cli.py run-exp --config {safe_config}")
                job.sbatch()
        if kubernetes:
            from src.orchestrator import load_experiment

            explore_list = load_experiment(experiment)
            idx_torerun = []
            for idx, config in enumerate(explore_list):
                if config in to_rerun:
                    idx_torerun.append(idx)

            click.echo(f"Index to rerun: {idx_torerun}")
            if output:
                from src.kubernetes import create_bash_script

                create_bash_script(
                    experiment=experiment, destination=output, index_map=idx_torerun
                )
                click.echo(f"Script created at {output}!")


@cli.command()
@click.option("-e", "--experiment", type=str, required=True)
@click.option("-r", "--remove-running", is_flag=True)
def clean_exp(experiment: str, remove_running: bool):
    """Remove failed run from experiment.

    Args:
        experiment : Path to experiment's root
        remove_running : Wether it should also remove runs with a RUNNING status

    """
    from src.orchestrator import clean_versions

    clean_versions(experiment, remove_running)


if __name__ == "__main__":
    rich_logger()
    cli()
