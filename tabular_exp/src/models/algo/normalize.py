import torch
from cirkit.backend.torch.circuits import TorchCircuit
from cirkit.backend.torch.layers.inner import TorchHadamardLayer, TorchSumLayer
from cirkit.backend.torch.layers.input import TorchCategoricalLayer
from cirkit.backend.torch.layers.optimized import TorchCPTLayer

from src.models.algo.remove_softplus import remove_softplus_pc


def normalize_pc(pc: TorchCircuit):
    with torch.no_grad():
        device = list(pc.parameters())[0].device
        remove_softplus_pc(pc)
        module_outputs: list[torch.Tensor] = []
        for layer, inputs in pc._address_book.lookup(module_outputs):
            if layer is None:
                return

            alpha = torch.ones((layer.num_folds, layer.num_output_units), device=device)
            if isinstance(layer, (TorchCPTLayer, TorchSumLayer)):
                layer.weight.nodes[0]._ptensor.data = layer.weight() * inputs[0].prod(
                    dim=1
                ).unsqueeze(1)
                alpha = layer.weight().sum(dim=-1)
                layer.weight.nodes[0]._ptensor.div_(alpha.unsqueeze(-1))
            elif isinstance(layer, TorchCategoricalLayer):
                alpha = layer.probs().sum(dim=-1)
                layer.probs.nodes[0]._ptensor.div_(alpha.unsqueeze(-1))
            elif isinstance(layer, TorchHadamardLayer):
                alpha = inputs[0].prod(dim=1)

            module_outputs.append(alpha)
