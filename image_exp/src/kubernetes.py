"""Helper function to run experiments on kubernetes clusters."""

from src.orchestrator import load_experiment


def create_bash_script(experiment: str, destination: str, index_map: list = None):
    """Create a bash script to launch an experiment on a kubernetes cluser.

    Args:
        experiment: Path to the experiment root folder
        destination: Path to the script
        index_map: Mapping from kubernetes index to experiment indexes
            useful when we cherrypick which experiments of the grid needs to be run.

    """
    if not index_map:
        config = load_experiment(experiment)
        total_exp = len(config)
        end_of_cmd = ""
    else:
        total_exp = len(index_map)
        end_of_cmd = f"-i '{index_map}'"
    script = ""
    for part in experiment.split("/")[::-1]:
        if part != "":
            exp_name = part
            break
    exp_name = "/".join(experiment.split("/")[1:])
    script += f'job_yaml=$(TOTAL_EXP={total_exp} EXP="{exp_name}" END_OF_CMD="{end_of_cmd}" envsubst <train-template.yaml)\n'
    script += "job=$(echo \"$job_yaml\" | kubectl create -f - | awk '{print $1}')\n"
    script += f'echo "Launched job for experience {exp_name}"\n'

    with open(destination, "w") as script_file:
        script_file.write(script)
