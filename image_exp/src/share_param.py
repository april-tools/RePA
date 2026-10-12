"""Base logic for patch-wise parameter sharing."""

import logging
from copy import copy
from math import sqrt
from typing import Any

import numpy as np
import torch
from cirkit.backend.torch.circuits import TorchCircuit
from cirkit.backend.torch.layers import TorchCategoricalLayer
from cirkit.backend.torch.layers.inner import TorchHadamardLayer, TorchSumLayer
from cirkit.backend.torch.layers.input import TorchInputLayer
from cirkit.backend.torch.layers.optimized import TorchCPTLayer
from cirkit.backend.torch.parameters.nodes import (
    TorchTensorParameter,
    TorchUnaryParameterOp,
)
from cirkit.backend.torch.parameters.parameter import TorchParameter
from cirkit.pipeline import compile as cirkit_compile
from cirkit.symbolic.circuit import Circuit
from cirkit.utils.scope import Scope
from torch.nn.parameter import Parameter

from src.custom_share_layer import get_custom_context
from src.monarch_layer import (
    TorchCPTMonarchLayer,
    TorchMonarchLayer,
    add_monarch_to_context,
    get_weight_shape,
)
from src.utils import patch_circuit_factory, patchify


def get_recurse_chain(
    conf: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """Return a list of config dictionnary for each recurse circuit level.

    Args:
        conf: Base configuration dictionnary

    Returns:
        List of config, mapping between placeholder num unit and actual num units

    """
    if "recurse_chain" in conf:
        recurse_chain = conf["recurse_chain"]
    else:
        number_recurse = int(
            np.log(conf["kernel_size"][0]) / np.log(conf["recurse_size"][0])
        )
        recurse_chain = [conf["recurse_size"] for _ in range(number_recurse)]

    if "units_chain" in conf:
        units_chain = conf["units_chain"]
    else:
        units_chain = [conf["num_units"] for _ in recurse_chain]

    unit_map = {}
    curr_i = 5
    placeholder_unit_chain = []
    for unit in units_chain:
        if unit not in unit_map:
            unit_map[unit] = curr_i
            curr_i += 1
        placeholder_unit_chain.append(unit_map[unit])

    tree_chain = []
    if conf["region_graph"] == "chow-liu-tree":
        tree_chain = list(conf["tree_chain"])

    config_chain = []
    for i in range(len(recurse_chain)):
        current_conf = {
            "circuit_type": "patch",
            "region_graph": conf["region_graph"],
            "num_units": placeholder_unit_chain[i],
            "kernel_size": recurse_chain[i],
            "num_classes": 1 if i == 0 else placeholder_unit_chain[i - 1],
            "channel": conf["channel"] if i == len(recurse_chain) - 1 else 1,
            "layer_type": conf["layer_type"],
            "optimizer": conf.get("optimizer"),
            "use_mixing_weights": not conf.get("use_monarch", False),
            "n_bank": conf.get("n_bank", 0),
            "one_input": not (i == len(recurse_chain) - 1),
        }
        if conf["region_graph"] == "chow-liu-tree":
            current_conf["clt_tree"] = tree_chain[i]
        config_chain.append(current_conf)
    return config_chain, {v: k for k, v in unit_map.items()}


def get_recurse_circ(conf: dict[str, Any]) -> tuple[TorchCircuit, Circuit]:
    """Build and compile a RePA circuit.

    Args:
        conf : configuration dictionnary

    Returns:
        Compiled circuit, symbolic circuit

    """
    # Only works for square images and patches
    recurse_chain, unit_map = get_recurse_chain(conf)
    number_recurse = len(recurse_chain)
    logging.error(f"number recurse {number_recurse}")
    # compute the depth of reucrsion to reach kernel size by stacking recurse_size
    context = get_custom_context(fold=True, optimize=True, semiring="lse-sum")

    if conf.get("use_monarch", False):
        context = add_monarch_to_context(context)
    current_conf = recurse_chain[-1]
    current_image_size = current_conf["kernel_size"]
    recurse_symb = patch_circuit_factory(**current_conf)
    sub_circ_chain = []
    for current_conf in reversed(recurse_chain[:-1]):
        sub_circ_chain.append(copy_circuit(recurse_symb))

        previous_image_size = copy(current_image_size)
        current_image_size = [
            current_image_size[0] * current_conf["kernel_size"][0],
            current_image_size[1] * current_conf["kernel_size"][1],
        ]

        sub_circ = patch_circuit_factory(**current_conf)
        recurse_symb, roots = stitch_existing_circuits(
            sub_circ,
            recurse_symb,
            previous_image_size,
            current_image_size,
            conf["channel"],
        )
    with context:
        recurse_circ = cirkit_compile(recurse_symb)
        for sub_symb in reversed(sub_circ_chain):
            sub_circ = cirkit_compile(sub_symb)
            share_param_like(recurse_circ, sub_circ)
        augment_units(
            recurse_circ,
            unit_map=unit_map,
            num_input_units=conf.get("num_input_units"),
        )

    return recurse_circ, recurse_symb


def get_clt_tree(config: dict[str, Any]) -> list[int]:
    """Retrieve the CLT tree corresponding to the config.

    Args:
        config: Config dictionnary

    Returns:
        CLT tree as a predecessors list

    Raises:
        Exception: raised when the CLT tree was not pre generated

    """
    if config.get("path_trees", False):
        from src.hclt import load_pregen_trees

        clt_tree = load_pregen_trees(config["path_trees"], config["kernel_size"])
        return clt_tree
    raise Exception("Missing Pregen HCLT tree")


def copy_circuit(circ: Circuit) -> Circuit:
    """Create a deep copy of a circuit (no parameter tying).

    Args:
        circ: Circuit to copy

    Returns:
        Copy of the circuit

    """
    from cirkit.symbolic.parameters import TensorParameter

    new_layers = []
    old_to_new = {}

    def copy_node(node):
        if isinstance(node, TensorParameter):
            new_node = TensorParameter(
                *node._shape,
                initializer=node.initializer,
                learnable=node.learnable,
                dtype=node.dtype,
            )
        else:
            new_node = copy(node)

        return new_node

    def copy_layer(layer):
        kwargs: dict[str, Any] = {
            pname: pgraph._process_nodes(copy_node)
            for pname, pgraph in layer.params.items()
        }
        kwargs.update(layer.config)
        return type(layer)(**kwargs)

    for layer in circ.layers:
        new_l = copy_layer(layer)
        old_to_new[layer] = new_l
        new_layers.append(new_l)

    new_in_layer = dict(
        (old_to_new[in_l], list(old_to_new[out_l] for out_l in out_layers))
        for in_l, out_layers in circ._in_nodes.items()
    )
    return Circuit(
        layers=new_layers,
        in_layers=new_in_layer,
        outputs=list(old_to_new[o] for o in circ.outputs),
    )


def stitch_existing_circuits(
    top_circuit: Circuit,
    patch_circuit: Circuit,
    kernel_size: tuple[int, int],
    image_size: tuple[int, int],
    channel: int,
):
    """Stitch the top circuits input's to the patch circuit's output.

    Basically, it copies the patch circuit $$N$$ times, where $$N$$ is the number
    of input nodes in the top circuit. Then, each input node in the top circuit is
    replaced by the output node of the corresponding patch circuit.
    Finally, each new patch circuit's scope is modified tobe non-overlapping patches

    Args:
        top_circuit: Symbolic top circuit
        patch_circuit: Symbolic patch circuit
        kernel_size: Patch dimension (H,W)
        image_size: Image dimensions (H,W)
        channel: Number of channels in the image/patch

    Returns:
        Stitched circuit

    """
    logging.info(f"Top Circuit : {top_circuit}")
    logging.info(f"Patch Circuit Params: {patch_circuit}")
    im_shape = image_size

    index_pixel = torch.arange(im_shape[0] * im_shape[1] * channel).reshape(
        1, channel, *im_shape
    )
    patch_fn = patchify(kernel_size, kernel_size)
    scope_order = patch_fn(index_pixel).reshape(
        -1, kernel_size[0] * kernel_size[1] * channel
    )
    top = top_circuit
    new_layers = top._nodes.copy()
    new_inputs = {node: list(inputs) for node, inputs in top._in_nodes.items()}
    for new_scope, input_node in zip(
        scope_order, list(top.layerwise_topological_ordering())[0], strict=True
    ):
        # Remove input node
        new_layers.remove(input_node)
        # add output of patch (create patch)
        patch = copy_circuit(patch_circuit)
        patch_input = list(patch.layerwise_topological_ordering())[0]
        for inp in patch_input:
            inp.scope = Scope([new_scope[list(inp.scope)[0]].item()])
        new_layers.extend(patch._nodes)

        # verify connections
        for node, inputs in top._in_nodes.items():
            if input_node in inputs:
                new_inputs[node].remove(input_node)
                new_inputs[node].extend(patch.outputs)
        new_inputs.update(patch._in_nodes)

    return Circuit(new_layers, new_inputs, top.outputs), patch.outputs


def copy_parameter(graph: TorchParameter, new_shape: list[int]) -> TorchParameter:
    """Deep copy of a given parameter graph.

    This function allows to change the change of the TensorParameter.

    Args:
        graph: Parameter graph
        new_shape: New shape for the TensorParameter

    Returns:
       New parameter graph

    Raises:
        Exception: raised if one of the nodes cannot be copied.

    """
    new_param_nodes = []
    copy_map = {}
    in_nodes = {}
    outputs = []
    for n in graph.topological_ordering():
        instance = type(n)
        config = n.config
        if isinstance(n, TorchTensorParameter):
            del config["shape"]
            new_param = instance(*new_shape, **config)
            new_param._ptensor = torch.nn.Parameter(
                torch.zeros((graph.num_folds, *new_shape))
            )

        elif isinstance(n, TorchUnaryParameterOp):
            config["in_shape"] = new_shape

            new_param = instance(**config)
        else:
            raise Exception(f"No copy implementation for parameter type: {instance}")
        new_param_nodes.append(new_param)
        copy_map[n] = new_param
        inputs = [copy_map[in_node] for in_node in graph.node_inputs(n)]
        if len(inputs) > 0:
            in_nodes[new_param] = inputs
    outputs = [copy_map[out_node] for out_node in graph.outputs]
    parameter = TorchParameter(
        modules=new_param_nodes, in_modules=in_nodes, outputs=outputs
    )
    return parameter


def share_param_like(
    base_circ: TorchCircuit,
    share_struct: TorchCircuit,
    should_init_mean: bool = False,
    should_freeze: bool = False,
    sum_noise_magnitude: float = 0,
):
    """Modify base_circ parameter to match share_struct's.

    This functions assumes that the first $$L=len(share_struct)$$ layers
    of base_circ are replication of share_struct for multiple patches.

    Args:
        base_circ: Circuit that needs parameter sharing
        share_struct: Parameter sharing structure to use
        should_init_mean: Wether the top circuit parameters should be
            initialized to implement the mean
        should_freeze: Wether the patch level parameter should be frozen
        sum_noise_magnitude: Magnitude of noise injected in the final share_struct
            layer's parameters. Default to 0 for no noise injection.

    """
    for idx, layer in enumerate(share_struct.layers):
        if isinstance(layer, TorchInputLayer):
            base_circ.layers[idx].probs = layer.probs
            if should_freeze:
                freeze_parameter(base_circ.layers[idx].probs)

        elif isinstance(layer, (TorchCPTLayer, TorchSumLayer)):
            internal_param = layer.weight
            has_new_nodes = False
            if layer.num_output_units != base_circ.layers[idx].num_output_units:
                new_parameter = copy_parameter(
                    layer.weight, base_circ.layers[idx].weight.nodes[0].shape
                )
                _, o, i = internal_param.nodes[0]._ptensor.data.shape
                _, goal_o, goal_i = new_parameter.nodes[0]._ptensor.data.shape
                num_input = goal_i // i
                num_output = goal_o // o
                new_parameter.nodes[0]._ptensor.data = (
                    internal_param.nodes[0]
                    ._ptensor.data.clone()
                    .repeat((1, num_output, num_input))
                )
                if sum_noise_magnitude != 0:
                    # Inject noise in the sum node
                    old_weight = new_parameter.nodes[0]._ptensor.clone()
                    old_weight_softmaxed = new_parameter().detach().cpu()
                    logging.info(
                        f"Weight magnitude: {old_weight.min()} {old_weight.max()}"
                    )
                    # Rescale the uniform noise to be between -1 and 1 and then scale it with the choosen noise magnitude
                    new_parameter.nodes[0]._ptensor.data += (
                        (torch.rand_like(new_parameter.nodes[0]._ptensor) * 2) - 1
                    ) * sum_noise_magnitude
                    new_weights = new_parameter.nodes[0]._ptensor.clone()
                    new_weights_softmaxed = new_parameter().detach().cpu()
                    logging.info(
                        f"Weight magnitude after noise: {new_weights.min()} {new_weights.max()} {new_weights_softmaxed.shape}"
                    )
                    from scipy.stats import entropy

                    logging.info(
                        f"KL Divergence (scipy entropy): {entropy(old_weight_softmaxed, new_weights_softmaxed, axis=1)}  {(old_weight_softmaxed - new_weights_softmaxed).abs().sum()}"
                    )

                has_new_nodes = True

                internal_param = new_parameter

            base_circ.layers[idx].weight = internal_param

            if should_freeze and not has_new_nodes:
                freeze_parameter(base_circ.layers[idx].weight)
        elif isinstance(layer, (TorchMonarchLayer, TorchCPTMonarchLayer)):
            base_circ.layers[idx].weight_in = layer.weight_in
            base_circ.layers[idx].weight_out = layer.weight_out

    if should_init_mean:
        init_mean(base_circ, len(share_struct.layers))


def augment_units(
    circ: TorchCircuit, unit_map: dict[int, int], num_input_units: int | None = None
):
    """Augment the number of units following a mapping.

    This function is useful as creating a circuit without sharing with a large number
    of units is slow and memory intense. Instead we augment the number of units once
    sharing is complete.

    Args:
        circ: Circuit to augment
        unit_map: Mapping from the current number of unit to another
        num_input_units: Number of input units if it does not follow the mapping

    """
    last_output_size = None
    for layer in circ.layers:
        if isinstance(layer, TorchCategoricalLayer):
            if num_input_units is None:
                num_input_units = unit_map.get(
                    layer.num_output_units, layer.num_output_units
                )

            new_shape = tuple(
                num_input_units if i in unit_map else i
                for i in layer.probs.nodes[0]._ptensor.shape[1:]
            )
            layer.probs.nodes[0]._ptensor = None
            layer.probs.nodes[0]._shape = new_shape
            if len(layer.probs.nodes) > 1:
                layer.probs.nodes[1]._in_shapes = (new_shape,)
            layer.num_output_units = num_input_units
            layer.probs.reset_parameters()

            last_output_size = layer.num_output_units
        if isinstance(layer, TorchHadamardLayer):
            layer.num_output_units = last_output_size
            layer.num_input_units = last_output_size
            last_output_size = layer.num_output_units
        elif isinstance(layer, (TorchCPTLayer, TorchSumLayer)):
            new_shape = tuple(
                unit_map.get(i, i) for i in layer.weight.nodes[0]._ptensor.shape[1:]
            )
            if len(layer.weight.nodes) == 3:
                # This is a MixingWeight parameter, we need to be careful
                layer.weight.nodes[0]._ptensor = None
                layer.weight.nodes[0]._shape = new_shape

                layer.weight.nodes[1]._in_shapes = (new_shape,)
                layer.weight.nodes[2]._in_shapes = (new_shape,)
            else:
                layer.weight.nodes[0]._ptensor = None
                layer.weight.nodes[0]._shape = new_shape

                if len(layer.weight.nodes) > 1:
                    layer.weight.nodes[1]._in_shapes = (new_shape,)

            layer.num_output_units = unit_map.get(
                layer.num_output_units, layer.num_output_units
            )
            layer.num_input_units = unit_map.get(
                layer.num_input_units, layer.num_output_units
            )
            layer.weight.reset_parameters()
            last_output_size = layer.num_output_units
        elif isinstance(layer, (TorchCPTMonarchLayer, TorchMonarchLayer)):
            layer.num_output_units = unit_map.get(
                layer.num_output_units, layer.num_output_units
            )

            layer.num_input_units = last_output_size

            in_shape, out_shape = get_weight_shape(
                int(sqrt(layer.num_input_units)), int(sqrt(layer.num_output_units))
            )

            for weight, new_shape in (
                (layer.weight_in, in_shape),
                (layer.weight_out, out_shape),
            ):
                for node_idx in range(len(weight.nodes)):
                    if isinstance(weight.nodes[node_idx], TorchTensorParameter):
                        weight.nodes[node_idx]._ptensor = None
                        weight.nodes[node_idx]._shape = new_shape
                    else:
                        weight.nodes[node_idx]._in_shapes = (new_shape,)
                weight.reset_parameters()

            layer.size_in = int(sqrt(layer.num_input_units))

            last_output_size = layer.num_output_units


def init_mean(circ: TorchCircuit, start_idx: int):
    """Initialize layers from a given index to the output to compute mean.

    Args:
        circ: Circuit we want to initialize
        start_idx: First layer to modify.

    """
    for layer in circ.layers[start_idx:]:
        if isinstance(layer, (TorchCPTLayer, TorchSumLayer)):
            param = layer.weight
            tensor = param.nodes[0]._ptensor
            inputs = tensor.shape[-1]

            param.nodes[0]._ptensor.data = torch.full(
                tensor.shape, torch.exp(torch.tensor(1 / inputs))
            )


def freeze_parameter(param: Parameter):
    """Freeze a parameter.

    Args:
        param: Parameter to freeze

    """
    for p in param.parameters():
        p.requires_grad = False


def test_parameter_sharing(
    composite_circ: TorchCircuit,
    patch_circ: TorchCircuit,
    image_size: tuple[int, int, int],
    kernel_size: tuple[int, int],
) -> bool:
    """Assert that the IPA circuit and IPA + Top circuit output's same likelihoods.

    Args:
        composite_circ: Circuit made of the patch circuit and a top circuit
        patch_circ: Patch circuit used for parameter sharing
        image_size: Size of the image (C,H,W)
        kernel_size: Size of the patches

    Returns:
        Wether the output are the same

    """
    with torch.no_grad():
        random_data = torch.randint(256, (1, *image_size), dtype=torch.int32).cuda()

        composite_circ = composite_circ.cuda()
        comp_ll = composite_circ(
            random_data.reshape(-1, image_size[0] * image_size[1] * image_size[2])
        ).item()
        composite_circ = composite_circ.cpu()

        torch.cuda.empty_cache()

        patch_fn = patchify(kernel_size, kernel_size)
        patched = patch_fn(random_data)
        patch_circ = patch_circ.cuda()
        patch_ll = (
            patch_circ(
                patched.reshape(-1, image_size[0] * kernel_size[0] * kernel_size[1])
            )
            .sum()
            .item()
        )
        patch_circ = patch_circ.cpu()

        del patched
        del patch_circ
        del random_data
        torch.cuda.empty_cache()

    logging.info(f"Patch log likelihood: {patch_ll}")
    logging.info(f"Composite log likelihood: {comp_ll}")

    return abs(patch_ll - comp_ll) < 0.01
