"""Backward sampling from a tensorized circuit.

For each address book entry, we track which samples have active paths through it:
    selections[entry_idx] = (sample_ids, folds, units)
where each is a 1-D tensor of the same length P (number of active paths). A single sample
can have multiple active paths in the same entry (from different branches of product
layers above), and these are all tracked together for efficient batched processing.
"""

import torch
from cirkit.backend.torch.circuits import TorchCircuit
from cirkit.backend.torch.layers import TorchInputLayer
from cirkit.backend.torch.layers.inner import TorchHadamardLayer, TorchSumLayer
from cirkit.backend.torch.layers.input import TorchCategoricalLayer, TorchGaussianLayer
from cirkit.backend.torch.layers.optimized import TorchCPTLayer
from torch import Tensor

# (sample_ids, folds, units) — all 1-D tensors of the same length
Selection = tuple[Tensor, Tensor, Tensor]


def _remap_folds(folds: Tensor, num_folds: int, param_folds: int) -> Tensor:
    """Map actual fold indices to parameter fold indices for shared layers."""
    if param_folds == num_folds:
        return folds
    return folds % param_folds


@torch.no_grad()
def sample(
    circuit: TorchCircuit,
    num_samples: int = 16,
    return_selections: bool = False,
    map: bool = False,
) -> Tensor:
    """Sample from a tensorized circuit using backward sampling.

    Args:
        circuit: A compiled, smooth, decomposable, normalized circuit.
        num_samples: Number of samples to draw.

    Returns:
        A tensor of shape (num_samples, num_variables) with sampled values.
    """
    device = next(circuit.parameters()).device
    entries = list(circuit.address_book)
    num_entries = len(entries)

    # selections[entry_idx] = (sample_ids, folds, units)
    selections: dict[int, Selection] = {}

    # Initialize root: all N samples start at fold=0, unit=0
    output_entry = entries[-1]
    root_idx = output_entry.in_module_ids[0][0]
    all_sample_ids = torch.arange(num_samples, dtype=torch.long, device=device)
    selections[root_idx] = (
        all_sample_ids,
        torch.zeros(num_samples, dtype=torch.long, device=device),
        torch.zeros(num_samples, dtype=torch.long, device=device),
    )

    # Output buffer
    samples = torch.zeros(
        num_samples, circuit.num_variables, dtype=torch.float, device=device
    )

    for entry_idx in range(num_entries - 2, -1, -1):
        entry = entries[entry_idx]
        if entry.module is None or entry_idx not in selections:
            continue

        if isinstance(entry.module, TorchInputLayer):
            _sample_input_layer(entry, selections[entry_idx], samples, map=map)
        elif isinstance(entry.module, TorchSumLayer):
            _sample_sum_layer(entry, selections[entry_idx], entries, selections)
        elif isinstance(entry.module, TorchCPTLayer):
            _sample_cpt_layer(entry, selections[entry_idx], entries, selections)
        elif isinstance(entry.module, TorchHadamardLayer):
            _sample_hadamard_layer(entry, selections[entry_idx], entries, selections)
        else:
            raise NotImplementedError(
                f"Backward sampling not implemented for {type(entry.module)}"
            )

        if not return_selections:
            del selections[entry_idx]

    if return_selections:
        return samples, selections
    else:
        return samples


def _get_fold_offsets(in_layer_ids: list[int], entries: list) -> dict[int, int]:
    offsets = {}
    cum = 0
    for mid in in_layer_ids:
        offsets[mid] = cum
        cum += entries[mid].module.num_folds
    return offsets


def _append_selection(
    selections: dict[int, Selection],
    mid: int,
    sample_ids: Tensor,
    folds: Tensor,
    units: Tensor,
) -> None:
    """Append paths to a child entry's selection."""
    if mid in selections:
        old_sids, old_folds, old_units = selections[mid]
        selections[mid] = (
            torch.cat([old_sids, sample_ids]),
            torch.cat([old_folds, folds]),
            torch.cat([old_units, units]),
        )
    else:
        selections[mid] = (sample_ids, folds, units)


def _dispatch_to_children_tuple(
    sample_ids: Tensor,  # (P,)
    concat_folds: Tensor,  # (P,)
    unit_values: Tensor,  # (P,)
    in_layer_ids: list[int],
    fold_offsets: dict[int, int],
    entries: list,
    selections: dict[int, Selection],
) -> None:
    """Given concatenated fold indices, resolve to child modules and append selections."""
    for mid in in_layer_ids:
        offset = fold_offsets[mid]
        child_num_folds = entries[mid].module.num_folds
        mask = (concat_folds >= offset) & (concat_folds < offset + child_num_folds)
        if not mask.any():
            continue
        idx = mask.nonzero(as_tuple=True)[0]
        _append_selection(
            selections,
            mid,
            sample_ids[idx],
            concat_folds[idx] - offset,
            unit_values[idx],
        )


def _dispatch_to_children(
    sample_ids: Tensor,  # (P,)
    concat_folds: Tensor,  # (P,)
    unit_values: Tensor,  # (P,)
    in_layer_ids: list[int],
    fold_offsets: dict[int, int],
    entries: list,
    selections: dict[int, Selection],
) -> None:
    """Given concatenated fold indices, resolve to child modules and append selections."""
    for mid in in_layer_ids:
        offset = fold_offsets[mid]
        child_num_folds = entries[mid].module.num_folds
        mask = (concat_folds >= offset) & (concat_folds < offset + child_num_folds)
        if not mask.any():
            continue
        idx = mask.nonzero(as_tuple=True)[0]
        _append_selection(
            selections,
            mid,
            sample_ids[idx],
            concat_folds[idx] - offset,
            unit_values[idx],
        )


def _sample_input_layer(
    entry,  # AddressBookEntry[TorchLayer],
    selection: Selection,
    samples: Tensor,  # (N, D)
    map: bool = False,
) -> None:
    """Sample from the selected unit of a categorical input layer."""
    if not isinstance(entry.module, (TorchGaussianLayer, TorchCategoricalLayer)):
        raise NotImplementedError(
            f"Top-down sampling not implemented for {type(entry.module)}"
        )

    if isinstance(entry.module, TorchCategoricalLayer):
        sample_ids, folds, units = selection

        if entry.module.logits is None:
            assert entry.module.probs is not None
            logits = torch.log(entry.module.probs())
        else:
            logits = entry.module.logits()

        # For shared layers, remap folds to parameter folds for logits indexing
        param_folds = _remap_folds(folds, entry.module.num_folds, logits.shape[0])

        # logits[param_folds, units] -> (P, C)
        selected_logits = logits[param_folds, units]

        if map:
            # Take the mode (argmax) instead of sampling
            sampled_values = selected_logits.argmax(dim=-1)
        else:
            sampled_values = torch.distributions.Categorical(
                logits=selected_logits
            ).sample()  # (P,)

        var_indices = entry.module.scope_idx[
            folds, 0
        ]  # (P,) — scope_idx uses actual folds
        samples[sample_ids, var_indices] = sampled_values.float()
    else:
        sample_ids, folds, units = selection

        mean = entry.module.mean()
        std = entry.module.stddev()

        # For shared layers, remap folds to parameter folds for logits indexing
        param_folds = _remap_folds(folds, entry.module.num_folds, mean.shape[0])

        # logits[param_folds, units] -> (P, C)
        selected_mean = mean[param_folds, units]
        selected_std = std[param_folds, units]

        sampled_values = torch.distributions.Normal(
            loc=selected_mean, scale=selected_std
        ).sample()  # (P,)

        var_indices = entry.module.scope_idx[
            folds, 0
        ]  # (P,) — scope_idx uses actual folds
        samples[sample_ids, var_indices] = sampled_values


def _sample_sum_layer(
    entry,  # AddressBookEntry[TorchLayer],
    selection: Selection,
    entries: list,
    selections: dict[int, Selection],
) -> None:
    """Sum layer: sample which of Ki*H inputs each path selects."""
    sample_ids, folds, units = selection

    weight = entry.module.weight()
    param_folds = _remap_folds(folds, entry.module.num_folds, weight.shape[0])
    selected_weights = weight[param_folds, units]  # Per-path weights: (P, Ki*H)
    input_idx = torch.distributions.Categorical(probs=selected_weights).sample()  # (P,)
    arity_branch = input_idx // entry.module.num_input_units
    unit_within = input_idx % entry.module.num_input_units

    fold_idx_h = entry.in_fold_idx[0]
    in_layer_ids = entry.in_module_ids[0]
    fold_offsets = _get_fold_offsets(in_layer_ids, entries)
    if isinstance(fold_idx_h, tuple):
        # The tuple shape encodes an identity (unsqueeze) mapping over the *concatenated*
        # child-fold space. With a single child we can append directly; with multiple children
        # we must dispatch the concatenated fold to the right child.
        if fold_idx_h == (None,):
            # unsqueeze dim=0: parent has 1 fold; arity slot h reads child concat-fold = h.
            child_concat_folds = (
                arity_branch
                if entry.module.arity > 1
                else torch.zeros_like(arity_branch)
            )
        else:
            # (slice(None), None) — unsqueeze dim=1: arity is 1; parent fold f reads concat-fold f.
            child_concat_folds = folds
        if len(in_layer_ids) == 1:
            _append_selection(
                selections, in_layer_ids[0], sample_ids, child_concat_folds, unit_within
            )
        else:
            _dispatch_to_children(
                sample_ids,
                child_concat_folds,
                unit_within,
                in_layer_ids,
                fold_offsets,
                entries,
                selections,
            )
    elif isinstance(fold_idx_h, Tensor):
        if fold_idx_h.shape[1] == 1 and entry.module.arity == 1:
            child_concat_folds = fold_idx_h[folds, 0]
        else:
            child_concat_folds = fold_idx_h[folds, arity_branch]
        _dispatch_to_children(
            sample_ids,
            child_concat_folds,
            unit_within,
            in_layer_ids,
            fold_offsets,
            entries,
            selections,
        )


def _sample_cpt_layer(
    entry,  # AddressBookEntry[TorchLayer],
    selection: Selection,
    entries: list,
    selections: dict[int, Selection],
) -> None:
    """CPT = Hadamard + Sum fused. Sample a unit, broadcast to all arity branches."""
    sample_ids, folds, units = selection

    weight = entry.module.weight()
    param_folds = _remap_folds(folds, entry.module.num_folds, weight.shape[0])
    selected_weights = weight[param_folds, units]  # Per-path weights: (P, Ki)
    unit_within = torch.distributions.Categorical(
        probs=selected_weights
    ).sample()  # (P,)

    fold_idx_h = entry.in_fold_idx[0]
    in_layer_ids = entry.in_module_ids[0]
    fold_offsets = _get_fold_offsets(in_layer_ids, entries)
    if isinstance(fold_idx_h, tuple):
        single_child = len(in_layer_ids) == 1
        for h in range(entry.module.arity):
            if fold_idx_h == (None,):
                # unsqueeze dim=0: arity slot h reads child concat-fold = h.
                child_concat_folds = torch.full_like(unit_within, h)
            else:
                # (slice(None), None): arity is 1 here; concat-fold = parent fold f.
                child_concat_folds = folds.clone()
            if single_child:
                _append_selection(
                    selections,
                    in_layer_ids[0],
                    sample_ids,
                    child_concat_folds,
                    unit_within,
                )
            else:
                _dispatch_to_children(
                    sample_ids,
                    child_concat_folds,
                    unit_within,
                    in_layer_ids,
                    fold_offsets,
                    entries,
                    selections,
                )
    elif isinstance(fold_idx_h, Tensor):
        for h in range(entry.module.arity):
            child_concat_folds = fold_idx_h[folds, h]  # (P,)
            _dispatch_to_children(
                sample_ids,
                child_concat_folds,
                unit_within,
                in_layer_ids,
                fold_offsets,
                entries,
                selections,
            )


def _sample_hadamard_layer(
    entry,  # AddressBookEntry[TorchLayer],
    selection: Selection,
    entries: list,
    selections: dict[int, Selection],
) -> None:
    """Hadamard: no sampling. Broadcast parent selection to all arity branches."""
    sample_ids, folds, units = selection

    fold_idx_h = entry.in_fold_idx[0]
    in_layer_ids = entry.in_module_ids[0]
    fold_offsets = _get_fold_offsets(in_layer_ids, entries)

    if isinstance(fold_idx_h, Tensor):
        for h in range(entry.module.arity):
            child_concat_folds = fold_idx_h[folds, h]  # (P,)
            _dispatch_to_children(
                sample_ids,
                child_concat_folds,
                units,
                in_layer_ids,
                fold_offsets,
                entries,
                selections,
            )
    elif isinstance(fold_idx_h, tuple):
        single_child = len(in_layer_ids) == 1
        for h in range(entry.module.arity):
            if fold_idx_h == (None,):
                child_concat_folds = torch.full_like(units, h)
            else:
                child_concat_folds = folds.clone()
            if single_child:
                _append_selection(
                    selections, in_layer_ids[0], sample_ids, child_concat_folds, units
                )
            else:
                _dispatch_to_children(
                    sample_ids,
                    child_concat_folds,
                    units,
                    in_layer_ids,
                    fold_offsets,
                    entries,
                    selections,
                )
