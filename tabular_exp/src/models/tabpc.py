from typing import Any

import torch
import tqdm
from cirkit.backend.torch.circuits import TorchCircuit
from cirkit.backend.torch.layers.inner import TorchSumLayer
from cirkit.backend.torch.layers.input import TorchInputLayer
from cirkit.backend.torch.layers.optimized import TorchCPTLayer
from cirkit.backend.torch.queries import IntegrateQuery
from cirkit.pipeline import PipelineContext
from cirkit.templates.data_modalities import tabular_data
from cirkit.templates.region_graph.graph import RegionGraph
from cirkit.templates import utils

from src.config_classes import CirkitConfig
from src.dataset.dataset import ContinuousFeature, DatasetInfo, DiscreteFeature
from src.models.cirkit_layers.fixed_sparse import (
    TorchSparseCPTLayer,
    TorchSparseSumLayer,
    get_sparse_context,
)
from src.models.cirkit_layers.share import (
    get_custom_context,
    share_accross_fold,
    share_one_param,
)
from src.models.generative_model import GenModel
from src.sampling import sample
from src.models.algo.normalize import normalize_pc


def config_to_compile_ctx(config: CirkitConfig) -> PipelineContext:
    if config.share_parameters in ("fold", "one"):
        return get_custom_context(fold=True, optimize=True, semiring="lse-sum")

    elif config.sparsity > 0:
        return get_sparse_context(
            fold=True, optimize=True, semiring="lse-sum", rank=config.sparsity
        )
    else:
        return PipelineContext(
            backend="torch", fold=True, optimize=True, semiring="lse-sum"
        )


def data_info_to_input_config(
    config: CirkitConfig, data_info: DatasetInfo
) -> list[dict[str, Any]]:
    input_layers = []
    for key in data_info.feature_order:
        match data_info.feature_info[key]:
            case DiscreteFeature(num_categories=num_categories):
                input_layers.append(
                    {
                        "name": "categorical",
                        "args": {
                            "num_categories": num_categories,
                            "probs_factory": utils.parameterization_to_factory(
                                get_parameterization(config)
                            ),
                        },
                    }
                )
            case ContinuousFeature():
                input_layers.append({"name": "gaussian", "args": {}})
            case _:
                raise ValueError(f"Invalid input info value for {key} : {value}")
    return input_layers


def disable_until(stop, circuit: TorchCircuit):
    rev_lay = list(reversed(circuit.layers))
    for idx, layer in enumerate(rev_lay):
        if isinstance(layer, (TorchSumLayer, TorchCPTLayer)):
            layer.weight.nodes[0]._ptensor = torch.nn.Parameter(
                torch.ones(layer.weight().shape) / layer.num_input_units
            )
            layer.weight.nodes[0]._ptensor.requires_grad_(False)
        if isinstance(layer, TorchInputLayer):
            break
        if stop == idx:
            break


def get_parameterization(config: CirkitConfig):
    match config.param_constraint:
        case "convex":
            return utils.Parameterization(activation="softmax", initialization="normal")
        case "positive":
            return utils.Parameterization(
                activation="softplus", initialization="uniform"
            )


class TabPC(GenModel):
    def __init__(self, config: CirkitConfig, data_info: DatasetInfo):
        super().__init__()
        self.config = config
        self.rg, self.symbolic_circuit = tabular_data(
            region_graph=config.region_graph,
            data=data_info.hclt_data,
            num_features=data_info.num_features,
            input_layers=data_info_to_input_config(config, data_info),
            sum_product_layer=config.layer_type,
            num_sum_units=config.num_sum_units,
            num_input_units=config.num_input_units,
            num_classes=1,
            sum_weight_param=get_parameterization(config),
            rg=RegionGraph.load_dict(config.rg_json)
            if config.rg_json is not None
            else None,
            return_rg=True,
        )
        self.compile_ctx = config_to_compile_ctx(config)

        self.circuit = self.compile_ctx.compile(self.symbolic_circuit)
        self.num_shared_layers = None
        if self.config.share_parameters == "one":
            share_one_param(self.circuit)
        elif self.config.share_parameters == "fold":
            self.num_shared_layers = share_accross_fold(self.circuit)

        if self.config.sparsity > 0:
            for layer in self.circuit.layers:
                if isinstance(layer, (TorchSparseCPTLayer, TorchSparseSumLayer)):
                    # layer.idx.nodes[0]._ptensor.uniform_(
                    #     0, layer.num_input_units
                    # ).floor_()
                    # layer.idx.nodes[0]._ptensor.data = torch.randint(
                    #     0, layer.num_input_units, layer.idx.nodes[0]._ptensor.shape
                    # )
                    #

                    pass

        if self.config.param_constraint == "convex":
            self._is_normalized = True
        else:
            self._is_normalized = False
        if config.disable_depth is not None:
            disable_until(config.disable_depth, self.circuit)
        self.circuit = torch.compile(self.circuit)
        self.marginal_query = IntegrateQuery(self.circuit)
        print(self.circuit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.log_likelihood(x)

    def log_likelihood(self, x: torch.Tensor) -> torch.Tensor:
        score = self.marginal_query(
            torch.nan_to_num(x, nan=0.0), integrate_vars=x.isnan()
        )
        if self._is_normalized:
            return score
        else:
            fake_data = torch.zeros((1, self.data_info.num_features), device=x.device)
            log_z = self.marginal_query(fake_data, integrate_vars=fake_data == 0)
            return score - log_z.squeeze(dim=0)

    def sample(self, num_samples: int) -> torch.Tensor:
        if not self._is_normalized:
            normalize_pc(self.circuit)
            self._is_normalized = True
        full_tens = []
        bs = 100
        for i in tqdm.trange(0, num_samples, bs):
            samples = sample(self.circuit, num_samples=bs)
            full_tens.append(samples)
        return torch.concat(full_tens)

    def get_frozen_config(self):
        return self.config.get_frozen_config(self.rg.dump_dict())
