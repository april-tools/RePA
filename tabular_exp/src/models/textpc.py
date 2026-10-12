import functools
from typing import Any

import torch
import tqdm
from cirkit.backend.torch.queries import IntegrateQuery
from cirkit.pipeline import PipelineContext
from cirkit.symbolic.parameters import ParameterFactory, mixing_weight_factory
from cirkit.templates import utils
from cirkit.templates.pgms import hmm
from cirkit.templates.region_graph.algorithms.linear import LinearTree
from cirkit.utils.scope import Scope
from cirkit.templates.region_graph.graph import RegionGraph

from src.config_classes import CirkitConfig
from src.dataset.dataset import TextDatasetInfo
from src.models.algo.normalize import normalize_pc
from src.models.cirkit_layers.share import (
    get_custom_context,
    share_accross_fold,
    share_cat_inputs,
    share_homogeneous_hmm,
    share_one_param,
    share_repa_hmm,
)
from src.models.generative_model import GenModel
from src.sampling import sample


def text_data(
    region_graph: str,
    num_features: int,
    vocab_size: int,
    input_layer: str,
    sum_product_layer: str,
    num_sum_units: int,
    num_input_units: int,
    num_classes: int,
    input_params: dict[str, utils.Parameterization] | None = None,
    sum_weight_param: utils.Parameterization | None = None,
    use_mixing_weights: bool = True,
    rg=None,
    return_rg=False,
):
    match region_graph:
        case "hmm":
            rg = LinearTree(num_features)

    # Get the input layer factory
    input_kwargs: dict[str, Any]
    match input_layer:
        case "categorical":
            input_kwargs = {"num_categories": vocab_size}
        case "binomial":
            input_kwargs = {"total_count": vocab_size}
        case "embedding":
            input_kwargs = {"num_states": vocab_size}
        case "gaussian":
            input_kwargs = {}
        case _:
            assert False
    if input_params is not None:
        input_kwargs.update(
            (name + "_factory", utils.parameterization_to_factory(param))
            for name, param in input_params.items()
        )
    input_factory = utils.name_to_input_layer_factory(input_layer, **input_kwargs)

    # Set the sum weight factory
    if sum_weight_param is None:
        sum_weight_param = utils.Parameterization(
            activation="softmax", initialization="normal"
        )
    sum_weight_factory = utils.parameterization_to_factory(sum_weight_param)

    # Set the nary sum weight factory
    nary_sum_weight_factory: ParameterFactory
    if use_mixing_weights:
        nary_sum_weight_factory = functools.partial(
            mixing_weight_factory, param_factory=sum_weight_factory
        )
    else:
        nary_sum_weight_factory = sum_weight_factory

    circuit = rg.build_circuit(
        input_factory=input_factory,
        sum_product=sum_product_layer,
        sum_weight_factory=sum_weight_factory,
        nary_sum_weight_factory=nary_sum_weight_factory,
        num_input_units=num_input_units,
        num_sum_units=num_sum_units,
        num_classes=num_classes,
        factorize_multivariate=True,
    )
    if return_rg:
        return rg, circuit
    return circuit


def config_to_compile_ctx(config: CirkitConfig) -> PipelineContext:
    if config.share_parameters in ("fold", "one", "homogeneous", "repa"):
        return get_custom_context(fold=True, optimize=True, semiring="lse-sum")

    else:
        return PipelineContext(
            backend="torch", fold=True, optimize=True, semiring="lse-sum"
        )


def get_parameterization(config: CirkitConfig):
    match config.param_constraint:
        case "convex":
            return utils.Parameterization(activation="softmax", initialization="normal")
        case "positive":
            return utils.Parameterization(
                activation="softplus", initialization="uniform"
            )


class TextPC(GenModel):
    def __init__(self, config: CirkitConfig, data_info: TextDatasetInfo):
        super().__init__()
        self.config = config
        self.data_info = data_info
        self.rg, self.symbolic_circuit = text_data(
            region_graph=config.region_graph,
            num_features=data_info.num_features,
            vocab_size=data_info.num_categories,
            input_layer="categorical",
            input_params={"probs": get_parameterization(config)},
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
        # self.symbolic_circuit = hmm(
        #     ordering=data_info.feature_order,
        #     input_layer="categorical",
        #     num_latent_states=config.num_sum_units,
        #     input_params={"probs": get_parameterization(config)},
        #     input_layer_kwargs={"num_categories": data_info.num_categories},
        #     weight_param=get_parameterization(config),
        # )
        self.compile_ctx = config_to_compile_ctx(config)

        self.circuit = self.compile_ctx.compile(self.symbolic_circuit)
        self.num_shared_layers = None
        if self.config.share_parameters == "one":
            share_one_param(self.circuit)
        elif self.config.share_parameters == "fold":
            self.num_shared_layers = share_accross_fold(self.circuit)
        elif self.config.share_parameters == "homogeneous":
            if self.config.region_graph != "hmm":
                raise ValueError(
                    f"Only HMM can be homogeneous, not {self.config.region_graph}"
                )
            share_homogeneous_hmm(self.circuit)
        elif self.config.share_parameters == "repa":
            if self.config.region_graph == "hmm":
                share_repa_hmm(self.circuit, patch_length=self.config.patch_size)

        self._is_normalized = config.param_constraint == "convex"
        self.marginal_query = IntegrateQuery(self.circuit)

        self.circuit = torch.compile(self.circuit)
        print(self.circuit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.log_likelihood(x)

    def log_likelihood(self, x: torch.Tensor) -> torch.Tensor:
        score = self.circuit(x)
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
        return self.config
