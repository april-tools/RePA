"""Collection of functions to create SLURM jobs."""

from simple_slurm import Slurm


def get_gpu_job_slurm(name: str, num_gpu: int = 1) -> Slurm:
    """Return a base SLURM job with n GPU, 16 cores and 128G RAM.

    Args:
        name: Job's name
        num_gpu: Number of GPU to use

    Returns:
        Base SLURM job

    """
    exclude_flag = "landonia[03-25],saxa,scotia08,"
    for i in range(7, 13):
        exclude_flag += f"damnii{str(i).zfill(2)},"

    exclude_flag = exclude_flag[:-1]
    job = Slurm(
        job_name=name,
        cpus_per_task=16,
        mem="128G",
        partition="Open-Research,ICF-Research",
        gres=f"gpu:{num_gpu}",
        time="48:00:00",
        output=f"./logs/%j-{name}.out",
        exclude=exclude_flag,
    )
    job.add_cmd("source  /home/s2893001/.brc")
    job.add_cmd("hostname")
    job.add_cmd('echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"')
    job.add_cmd("nvidia-smi")
    job.add_cmd("cd  /home/s2893001/projects/pconv")
    job.add_cmd("conda activate ./.conda")
    job.add_cmd('echo "ready to start job"')
    return job


def get_cpu_job_slurm(name: str) -> Slurm:
    """Return a base CPU SLURM job with 1 core and 8G RAM.

    Args:
        name: Job's name

    Returns:
        Base SLURM job

    """
    job = Slurm(
        job_name=name,
        cpus_per_task=1,
        mem="8G",
        partition="Open-Research,ICF-Research",
        time="3:00:00",
        output=f"./logs/%j-{name}.out",
    )
    job.add_cmd("source  /home/s2893001/.brc")
    job.add_cmd("hostname")
    job.add_cmd("cd  /home/s2893001/projects/pconv")
    job.add_cmd("conda activate ./.conda")
    return job


def get_herman_job_slurm(name: str, num_gpu: int = 1) -> Slurm:
    """Return a base SLURM job with n GPU, 4 cores and 128G RAM.

    Specifically on Herman nodes.

    Args:
        name: Job's name
        num_gpu: Number of GPU to use

    Returns:
        Base SLURM job

    """
    job = Slurm(
        job_name=name,
        cpus_per_task=4,
        mem="128G",
        partition="ICF-Research",
        gres=f"gpu:{num_gpu}",
        time="48:00:00",
        output=f"./logs/%j-{name}.out",
        nodelist="herman",
    )
    job.add_cmd("source  /home/s2893001/.brc")
    job.add_cmd("hostname")
    job.add_cmd('echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"')
    job.add_cmd("nvidia-smi")
    job.add_cmd("cd  /home/s2893001/projects/pconv")
    job.add_cmd("conda activate ./.conda")
    job.add_cmd('echo "ready to start job"')
    return job
