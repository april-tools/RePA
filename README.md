# Patching Up Circuit Learning on Images

This repository contains the code necessary to reproduce the results from our paper ["Patching Up Circuit Learning on Images"](placeholder)
submitted at Neurips26.

## Organization

Here we detail the general content of each folder:

- `clusters`: files to build a docker container containing the python environment and to run on kubernetes.
- `datasets`: empty directory that should contain datasets.
- `experiments`: definitions of the experiments that were run for the paper without the results.
- `experiments_results`: raw results of the experiments, excluding checkpoint files.
- `hclt_trees`: precomputed chow-liu-trees used by the training procedure to (1) ensure reproducibility, (2) reduce training time.
- `scripts`: data processing scripts to create the dataset `*.pt` files.
- `src`: source code defining training and evaluation procedures, model building and colour transforms.

## Data availability

We use three datasets, ImageNet32, ImageNet64 and CelebA. These datasets can all be downloaded from their respective websites.

### ImageNet

You will first have to create an account if you do not have one already, then you can head to the [download page](https://image-net.org/download-images.php),
specifically to the section "Download downsampled image data (32x32, 64x64)".
Download train and val for 32 and 64 in the "\*.npz" format, note that the training set is in two parts for 64.

In the `datasets/imagenet` folder, create the following directories:

- `Imagenet32_train_npz`: containing the npz for the train set
- `Imagenet32_val_npz`: containing the npz for the validation set
- `Imagenet64_train_npz`: containing the two npz for the train set
- `Imagenet64_val_npz`: containing the npz for the validation set

Then, in the terminal, go to `datasets/imagenet` with `cd` and run:

```bash
python ../../scripts/compress_imagenet.py
```

This should create four "\*.pt" files: `imagenet32_train.pt`, `imagenet32_val.pt`, `imagenet64_train.pt` and `imagenet64_val.pt`

### CelebA

For CelebA we use the torchvision datasets, you can enable download in the script
but it often fails so you might have to download from their [drive](https://drive.google.com/drive/folders/0B7EVK8r0v71pWEZsZE9oNnFzTm8?resourcekey=0-5BR16BdXnb8hVj6CNHKzLg) yourself.

Once this is done, you can directly run the script:

```bash
python scripts/compress_celeba.py
```

This should create three files inside `datasets/celeba`: `celeba_train.pt`, `celeba_valid.pt` and `celeba_test.pt`.

## Installation

We recommend using `uv` to reproduce our environment.

```bash
uv sync
```

## Training

### Batch jobs

Our repo is primarily designed for batched experiments, you will find our yaml job configurations inside the `./experiments` folder.

For example, one can use:

```bash
python cli.py start-experiment -e experiments/IPA/adam-im32
```

To run all our IPA configs on ImageNet 32.
If you are on a Slurm cluster, you can add the `-S` flag to launch each experiment as an independent job.

### Single experiment

If you only want to launch a single run, you can use `run-exp` directly with a configuration passed as a JSON string:

```bash
python cli.py run-exp -c '{"experiment_path": "experiments/IPA/adam-im32", ...}'
```

This is mostly used internally when a batch job dispatches individual runs, but it can be used for a single configuration.

## Kubernetes

If you run on a Kubernetes cluster instead of Slurm, you can generate a launch script for a given experiment with:

```bash
python cli.py get-script -e experiments/IPA/adam-im32 -o launch.sh
```

Under the hood, each grid element is then run through `run-exp-kube`, which picks the right configuration based on the job completion index. You usually don't need to call it yourself, but it accepts an optional `-i` index map so you can re-run only a subset (e.g. missing configs):

```bash
python cli.py run-exp-kube -e experiments/IPA/adam-im32 -i "[3,5,7]"
```

> [!CAUTION]
> As our Kubernetes setting is probably quite specific, I would advise against using it blindly.

## Checking on experiments

To inspect the status of every run in an experiment, use:

```bash
python cli.py check-exp -e experiments/IPA/adam-im32
```

Adding `-f` (failed) and/or `-m` (missing) will look for runs that need to be relaunched. If your experiment lives on Kubernetes, add the `-k` flag and provide an `-o` output path to write a script that re-runs the failed/missing configs.

## Evaluation

### Sampling

To test sampling on every completed run of an experiment:

```bash
python cli.py test-sampling -e experiments/IPA/adam-im32
```

Add `-g` to allow sampling to use the GPU, or `-S` to submit the job to a Slurm cluster.

It will create a file called `sampling_metrics.csv` with the FID and KID metrics as well as a `samples` folder.

### Speed

To measure the efficiency of every completed run:

```bash
python cli.py test-speed -e experiments/IPA/adam-im32
```

It will produce a `time.csv` file logging max memory usage, average time per step, FLOPs and number of parameters.

## Utilities

### Chow-Liu trees

For reproducibility and faster training, CLTs are precomputed. To generate the trees for a set of patch sizes:

```bash
python cli.py gen-tree -k "[[2,2],[4,4]]" -p hclt_trees -d imagenet32
```

For RePA on CLT, you can also generate trees from the output of an existing model checkpoint with:

```bash
python cli.py gen-tree-patch -m path/to/model.ckpt -k "[[2,2],[4,4]]" -p hclt_trees -d imagenet32
```

In both cases, `-k` expects the patch sizes formatted as `"[[2,2],[4,4],...]"`.

### Trimming checkpoints

Training checkpoints keep a lot of state we don't need for evaluation (optimizer states, schedulers, callbacks, ...). To strip that out and keep only what's necessary:

```bash
python cli.py trim-ckpt -e experiments/IPA/adam-im32
```
