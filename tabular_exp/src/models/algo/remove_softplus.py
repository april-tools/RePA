import torch
from cirkit.backend.torch.graph.modules import FoldIndexInfo
from cirkit.backend.torch.layers.inner import TorchSumLayer
from cirkit.backend.torch.layers.input import TorchCategoricalLayer
from cirkit.backend.torch.layers.optimized import TorchCPTLayer
from cirkit.backend.torch.parameters.nodes import (
    TorchSoftplusParameter,
    TorchTensorParameter,
)
from cirkit.backend.torch.parameters.parameter import (
    TorchParameter,
)


def build_fold_idx_without(parameter, operator_cls):
    nodes = list(
        mod
        for mod in parameter.topological_ordering()
        if not isinstance(mod, operator_cls)
    )
    in_fold_idx = dict()
    out_fold_idx = []
    idx = 0
    idx_map = {i: i for i in range(len(parameter.nodes))}
    for old_idx, entry in enumerate(parameter.address_book):
        if isinstance(entry.module, operator_cls):
            idx_map[old_idx] = entry.in_module_ids[0][0]
            continue
        if entry.module is not None:
            in_fold_idx[idx] = []

            for in_modules, folds in zip(entry.in_module_ids, entry.in_fold_idx):
                list_fold = (
                    list(range(entry.module.num_folds)) if len(folds) == 0 else folds
                )
                for in_fold in list_fold:
                    in_fold_idx[idx].append([(idx_map[in_modules[0]], in_fold)])
        else:
            for in_modules, folds in zip(entry.in_module_ids, entry.in_fold_idx):
                list_fold = (
                    list(range(entry.module.num_folds)) if len(folds) == 0 else folds
                )
                for in_fold in list_fold:
                    out_fold_idx.extend([(idx_map[in_modules[0]], int(in_fold))])
        idx += 1
    return FoldIndexInfo(
        in_fold_idx=in_fold_idx, out_fold_idx=out_fold_idx, ordering=nodes
    )


def remove_from_param(parameter, operator_cls):
    nodes = list(
        mod
        for mod in parameter.topological_ordering()
        if not isinstance(mod, operator_cls)
    )
    in_nodes = {}
    outputs = []
    buff = None
    for node, input_nodes in parameter._in_nodes.items():
        if isinstance(node, operator_cls):
            buff = input_nodes
        else:
            in_nodes[node] = []
            for inn in input_nodes:
                if isinstance(node, operator_cls):
                    in_nodes[node].extend(buff)
                else:
                    in_nodes[node].append(inn)
    for out in parameter._outputs:
        if isinstance(out, operator_cls) and buff is not None:
            outputs.extend(buff)
        else:
            outputs.append(out)
    return nodes, in_nodes, outputs


def remove_operator(parameter, operator_cls):
    fold_idx_info = build_fold_idx_without(parameter, operator_cls)
    nodes, in_nodes, outputs = remove_from_param(parameter, operator_cls)
    return TorchParameter(
        modules=nodes, in_modules=in_nodes, outputs=outputs, fold_idx_info=fold_idx_info
    )


def remove_softplus(parameter):
    new_param = remove_operator(parameter, TorchSoftplusParameter)
    for node in parameter.nodes:
        if isinstance(node, TorchTensorParameter):
            node._ptensor.data = torch.nn.functional.softplus(node._ptensor)
    return new_param


def remove_softplus_pc(pc):
    for layer in pc.layers:
        if isinstance(layer, (TorchSumLayer, TorchCPTLayer)):
            layer.weight = remove_softplus(layer.weight)
        if isinstance(layer, TorchCategoricalLayer):
            if layer.logits is not None:
                layer.logits = remove_softplus(layer.logits)
            if layer.probs is not None:
                layer.probs = remove_softplus(layer.probs)
