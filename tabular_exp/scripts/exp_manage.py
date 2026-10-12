from pathlib import Path
from typing import Literal

import yaml
from tyro.extras import SubcommandApp

exp_manager = SubcommandApp()
GIT_HEAD_TAG = "tag:yaml.org,2002:python/object/new:git.refs.head.Head"


class TempLoader(yaml.SafeLoader):
    pass


def ignore_git_head(loader, node):
    return None


TempLoader.add_constructor(GIT_HEAD_TAG, ignore_git_head)


@exp_manager.command(name="check")
def check_statuses(
    exp_path: Path, display: Literal["none", "train", "sampling", "perf"] = "train"
) -> None:
    training_statuses = {"RUNNING": [], "FAILED": [], "SUCCESS": [], "UNKNOWN": []}

    perf_statuses = {
        "RUNNING": [],
        "FAILED": [],
        "SUCCESS": [],
        "UNKNOWN": [],
        "PENDING": [],
    }
    sample_statuses = {
        "RUNNING": [],
        "FAILED": [],
        "SUCCESS": [],
        "UNKNOWN": [],
        "PENDING": [],
    }
    for status_file in exp_path.glob("runs/*/summary.yaml"):
        with status_file.open("r") as f:
            status = yaml.load(f, Loader=TempLoader)

        match status["train_status"]:
            case "RUNNING" | "SUCCESS" | "FAILED":
                training_statuses[status["train_status"]].append(
                    status_file.parent.name
                )
            case _:
                training_statuses["UNKNOWN"].append(status_file.parent.name)

        if "performance_status" in status:
            match status["performance_status"]:
                case "RUNNING" | "SUCCESS" | "FAILED" | "PENDING":
                    perf_statuses[status["performance_status"]].append(
                        status_file.parent.name
                    )
                case _:
                    perf_statuses["UNKNOWN"].append(status_file.parent.name)

        if "sample_status" in status:
            match status["sample_status"]:
                case "RUNNING" | "SUCCESS" | "FAILED" | "PENDING":
                    sample_statuses[status["sample_status"]].append(
                        status_file.parent.name
                    )
                case _:
                    sample_statuses["UNKNOWN"].append(status_file.parent.name)

    print("--- TRAINING ---")
    print(
        f"Running : {len(training_statuses['RUNNING'])}, Failed : {len(training_statuses['FAILED'])}, Succeed: {len(training_statuses['SUCCESS'])}, Unknown : {len(training_statuses['UNKNOWN'])}"
    )

    print("--- SAMPLING ---")
    print(
        f"Running : {len(sample_statuses['RUNNING'])}, Failed : {len(sample_statuses['FAILED'])}, Succeed: {len(sample_statuses['SUCCESS'])}, Unknown : {len(sample_statuses['UNKNOWN'])}"
    )

    print("--- PERFORMANCE ---")
    print(
        f"Running : {len(perf_statuses['RUNNING'])}, Failed : {len(perf_statuses['FAILED'])}, Succeed: {len(perf_statuses['SUCCESS'])}, Unknown : {len(perf_statuses['UNKNOWN'])}"
    )

    to_display = []
    match display:
        case "train":
            to_display = training_statuses["FAILED"]
        case "sampling":
            to_display = sample_statuses["FAILED"]
        case "perf":
            to_display = perf_statuses["FAILED"]
    for exp in to_display:
        print(exp)


if __name__ == "__main__":
    exp_manager.cli()
