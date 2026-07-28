"""Module to construct HCLT region graph.

most of the logic is copy pasted from the MonarchCircuits repository.
https://github.com/wangben88/MonarchCircuits/blob/master/monarch_juice/structures/HCLTMonarch.py

Zhang, H., Dang, M., Wang, B., Ermon, S., Peng, N., & Van den Broeck, G. (2025, July).
Scaling Probabilistic Circuits via Monarch Matrices. Proceedings of the 42th International
Conference on Machine Learning (ICML).
"""

import os
import random

import networkx as nx
import numpy as np
import torch
import tqdm

from src.benchmark_logic import retrieve_datamodule
from src.utils import dataloader_to_tensor


def mutual_information(x1: torch.tensor, x2: torch.tensor, num_bins: int, sigma: float):
    """Compute mutual information between tensors. Copied from MonarchCircuits."""
    assert x1.device == x2.device

    device = x1.device
    b, k1 = x1.size()
    k2 = x2.size(1)

    x1 = (x1 - torch.min(x1)) / (torch.max(x1) - torch.min(x1) + 1e-8)
    x2 = (x2 - torch.min(x2)) / (torch.max(x2) - torch.min(x2) + 1e-8)

    bins = torch.linspace(0, 1, num_bins, device=device)

    x1p = torch.exp(
        -0.5 * (x1.unsqueeze(2) - bins.view(1, 1, -1)).pow(2) / sigma**2
    )  # (b, k1, n_bin)
    x2p = torch.exp(
        -0.5 * (x2.unsqueeze(2) - bins.view(1, 1, -1)).pow(2) / sigma**2
    )  # (b, k2, n_bin)

    x12p = (
        torch.einsum(
            "bia,baj->ij",
            x1p.reshape(b, k1 * num_bins, 1),
            x2p.reshape(b, 1, k2 * num_bins),
        ).reshape(k1, num_bins, k2, num_bins)
        / b
    )

    x1p_norm = (x1p / x1p.sum(dim=2, keepdim=True)).mean(dim=0)
    x2p_norm = (x2p / x2p.sum(dim=2, keepdim=True)).mean(dim=0)
    x12p_norm = x12p / x12p.sum(dim=(1, 3), keepdim=True)  # (k1, n_bin, k2, n_bin)

    m1 = -(x1p_norm * torch.log(x1p_norm + 1e-4)).sum(dim=1)
    m2 = -(x2p_norm * torch.log(x2p_norm + 1e-4)).sum(dim=1)
    m12 = -(x12p_norm * torch.log(x12p_norm + 1e-4)).sum(dim=(1, 3))

    mi = m1.unsqueeze(1) + m2.unsqueeze(0) - m12
    return mi


def mutual_information_chunked(
    x1: torch.tensor, x2: torch.tensor, num_bins: int, sigma: float, chunk_size: int
):
    """Compute chunked mutual information for images. Copied from MonarchCircuits."""
    k = x1.size(1)
    mi = torch.zeros([k, k])
    for x_s in range(0, k, chunk_size):
        x_e = min(x_s + chunk_size, k)
        for y_s in range(0, k, chunk_size):
            y_e = min(y_s + chunk_size, k)

            mi[x_s:x_e, y_s:y_e] = mutual_information(
                x1[:, x_s:x_e], x2[:, y_s:y_e], num_bins, sigma
            )

    return mi


def chow_liu_tree(mi: np.ndarray) -> np.ndarray:
    """Construct the CLT from mutual information. Copied from MonarchCircuits."""
    k = mi.shape[0]
    g = nx.graph()
    for v in range(k):
        g.add_node(v)
        for u in range(v):
            g.add_edge(u, v, weight=-mi[u, v])

    t = nx.minimum_spanning_tree(g)

    # convert the graph to a predecessors list
    root = nx.center(t)[0]
    clt = nx.bfs_tree(t, root)
    n = t.number_of_nodes()
    predecessors = -1 * np.ones(n, dtype=int)
    for parent, child in clt.edges():
        predecessors[child] = parent
    return predecessors, t


def construct_hclt_vtree(x, num_bins, sigma, chunk_size):
    """Construct the HCLT tree from the data. Copied from MonarchCircuits."""
    mi = (
        mutual_information_chunked(x, x, num_bins, sigma, chunk_size=chunk_size)
        .detach()
        .cpu()
        .numpy()
    )
    return chow_liu_tree(mi)


def get_hclt(
    kernel_size: tuple[int, int], channel: int, data: torch.Tensor
) -> np.ndarray:
    """Compute CLT for a given patch size.

    Args:
        kernel_size: Patch size
        channel: Number of channels
        data: Data used for mutual information

    Returns:
        Tree as predecessors list

    """
    from src.utils import patchify

    patch_fn = patchify(kernel_size, kernel_size, compile=False)
    data = patch_fn(data).reshape(
        (
            -1,
            kernel_size[0] * kernel_size[1] * channel,
        )
    )
    clt_tree, _ = construct_hclt_vtree(data, num_bins=64, sigma=0.02, chunk_size=32)
    return clt_tree


def pregenerate_trees(dataset: str, path: str, kernel_sizes: list[tuple[int, int]]):
    """Generate and save CLT for different patch sizes.

    Args:
        dataset: Name of the dataset to use
        path: Path to tree folder storage
        kernel_sizes: Different patch size used for generation

    """
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    config = {"dataset": dataset}
    datamodule = retrieve_datamodule(config)
    datamodule.setup("train")
    data_clt = dataloader_to_tensor(datamodule.train_dataloader(), num_samples=2000)

    for kernel in kernel_sizes:
        tree = get_hclt(kernel, config["channel"], data_clt)
        np.savetxt(
            os.path.join(path, f"hclt_{kernel[0]}_{kernel[1]}.csv"), tree, delimiter=","
        )


def pregenerate_patch_trees(
    dataset: str, path: str, ckpt_path: str, kernel_sizes: list[tuple[int, int]]
):
    """Generate and save CLT for different patch sizes on the output of a trained PC.

    Args:
        dataset: Name of the dataset to use
        path: Path to tree folder storage
        ckpt_path: Path to the checkpoint used for the trained PC
        kernel_sizes: Different patch size used for generation

    """
    from src.benchmark_logic import BenchPCImage

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    patch_module = BenchPCImage.load_from_checkpoint(
        ckpt_path, map_location="cuda", load_composite=True
    )
    config = {"dataset": dataset}
    datamodule = retrieve_datamodule(config)
    datamodule.setup("train")
    embeddings = []
    new_size = (
        1,
        patch_module.image_size[0] // patch_module.kernel_size[0],
        patch_module.image_size[1] // patch_module.kernel_size[1],
    )
    with torch.inference_mode():
        for batch in tqdm.tqdm(datamodule.train_dataloader()):
            patched = patch_module.prepare_batch(batch).cuda()
            emb = patch_module.circuit(patched).cpu()

            emb = emb.reshape(-1, *new_size)
            embeddings.append(emb)
    embeddings_tensor = torch.concat(embeddings)

    for kernel in kernel_sizes:
        tree = get_hclt(kernel, 1, embeddings_tensor)
        save_dir = ckpt_path.split("/")[-4]
        os.makedirs(os.path.join(path, save_dir), exist_ok=True)
        np.savetxt(
            os.path.join(
                path,
                save_dir,
                f"hclt_{kernel[0]}_{kernel[1]}.csv",
            ),
            tree,
            delimiter=",",
        )


def load_pregen_trees(path_trees: str, kernel_size: tuple[int, int]) -> np.ndarray:
    """Load a precomputed CLT.

    Args:
        path_trees: Path to the saved trees
        kernel_size: Patch size

    Returns:
        The tree as a predecessors list

    """
    return load_tree_file(
        os.path.join(
            path_trees,
            f"hclt_{kernel_size[0]}_{kernel_size[1]}.csv",
        )
    )


def load_from_checkpoint_path(
    path_trees: str, ckpt_path: str, kernel_size: tuple[int, int]
) -> np.ndarray:
    """Load a precomputed CLT from a trained PC output.

    Args:
        path_trees: Path to the saved trees
        ckpt_path: Path to the checkpoint of the model
        kernel_size: Patch size

    Returns:
        The tree as a predecessors list

    """
    run_name = ckpt_path.split("/")[-4]
    path = os.path.join(
        path_trees, run_name, f"hclt_{kernel_size[0]}_{kernel_size[1]}.csv"
    )
    return load_tree_file(path)


def load_tree_file(path: str) -> np.ndarray:
    """Load a tree from a csv.

    Args:
        path: Path to the CSV file

    Returns:
        The tree as a predecessors list

    """
    return (
        np.loadtxt(
            path,
            delimiter=",",
        )
        .astype(np.int32)
        .tolist()
    )
