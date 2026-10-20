# Experiments on tabular datasets

## Organization

Here is an overview of each folder:

- `data_tabpc`: a copy of the data used for TabPC.
- `experiments`: definitions of the experiments run for the paper, excluding results.
- `experiments_results`: raw experiment results, excluding checkpoint files.
- `notebooks`: notebooks for analyzing and plotting results.
- `scripts`: a script for checking the status of running experiments.
- `src`: source code for training and evaluation procedures, model building, and preprocessing.

## Data availability

All data used for these experiments come from public [UCI datasets](https://archive.ics.uci.edu/).
They were preprocessed using the procedure employed by [TabDiff](https://github.com/MinkaiXu/TabDiff). Specifically, we used the scripts from [TabPC](https://github.com/april-tools/tabpc).
The preprocessed data are available in the `data_tabpc` folder.

## Installation

We recommend using `uv` to reproduce our environment.

```bash
uv sync
```

## Training

### Batch jobs

Our repository is primarily designed for batched experiments. You can find our YAML job configurations in the `./experiments` folder.

For example, you can run:

```bash
python slurm_grid.py experiments/NoPa
```

This runs all our NoPA/FullPC comparisons across all datasets. It uses the Submitit library, so it can also run on non-SLURM clusters, although the experiments will run in the background.

### Single experiment

If you want to launch a single run, you can use `main.py` directly, passing a configuration through the [tyro](https://brentyi.github.io/tyro/) dataclass CLI:

```bash
python main.py --dataset adult --batch-size 2048 --stopping-delta 0 --patience 20 --epochs 500 --model.layer-type cp --model.region-graph chow-liu-tree --model.num-units 1024 --model.share_parameters fold optim:radam --optim.lr 0.1 --optim.batch-acc 1
```

## Checking experiments

To inspect the status of every run in an experiment, use:

```bash
python scripts/exp_manage.py check --exp-path experiments/IPA/adam-im32
```

You can use the `--display` argument with a stage (`none`, `train`, `sampling`, or `perf`) to see which configurations failed at that stage.

## Evaluation

Unlike in `image_exp`, all evaluations follow the same procedure. We compute test BPD, sampling quality, and performance.
