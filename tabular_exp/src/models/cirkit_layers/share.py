"""Custom layers allowing patch parameter sharing."""

import logging

import torch
from cirkit.backend.torch.circuits import TorchCircuit
from cirkit.backend.torch.compiler import TorchCompiler
from cirkit.backend.torch.layers.inner import TorchSumLayer
from cirkit.backend.torch.layers.input import TorchCategoricalLayer
from cirkit.backend.torch.layers.optimized import TorchCPTLayer
from cirkit.backend.torch.optimization.layers import CandecompPattern
from cirkit.backend.torch.optimization.registry import LayerOptMatch
from cirkit.backend.torch.parameters.nodes import (
    TorchTensorParameter,
    TorchUnaryParameterOp,
)
from cirkit.backend.torch.parameters.parameter import TorchParameter
from cirkit.backend.torch.semiring import SumProductSemiring
from cirkit.pipeline import PipelineContext
from cirkit.symbolic.layers import CategoricalLayer, SumLayer
from torch import Tensor


from cirkit.backend.torch.graph.modules import FoldIndexInfo


def share_one_param(cc: TorchCircuit):
    single_param = None
    for layer in cc.layers:
        if (
            isinstance(layer, (TorchSharedCPTLayer, TorchSharedSumLayer))
            and layer.num_output_units != 1
        ):
            if single_param is None:
                param = layer.weight
                single_param = copy_parameter(param, new_fold=1)

            layer.weight = single_param


def share_accross_fold(cc: TorchCircuit):
    num_shared = 0
    for layer in cc.layers:
        if isinstance(layer, (TorchSharedCPTLayer, TorchSharedSumLayer)):
            param = layer.weight
            if param.num_folds > 1:
                logging.info(f"Sharing layer {layer} with fold {param.num_folds}")
                layer.weight = copy_parameter(param, new_fold=1)
                num_shared += 1
    return num_shared


def share_cat_inputs(cc: TorchCircuit):
    single_param = None
    for layer in cc.layers:
        if isinstance(layer, (TorchSharedCategoricalLayer)):
            if single_param is None:
                param = layer.probs
                single_param = copy_parameter(param, new_fold=1)

            layer.probs = single_param


def share_homogeneous_hmm(cc: TorchCircuit):
    share_cat_inputs(cc)
    num_shared = 0
    single_param = None
    for layer in cc.layers:
        if isinstance(layer, (TorchSharedCPTLayer, TorchSharedSumLayer)):
            param = layer.weight
            if param.num_folds > 1:
                logging.info(f"Sharing layer {layer} with fold {param.num_folds}")
                layer.weight = copy_parameter(param, new_fold=1)
                num_shared += 1
            elif param.num_folds == 1 and layer.num_output_units != 1:
                # Single fold means it's a weight in the latent space
                if single_param is None:
                    param = layer.weight
                    single_param = copy_parameter(param, new_fold=1)

                layer.weight = single_param
    return num_shared


def share_repa_hmm(cc: TorchCircuit, patch_length: int):
    num_shared = 0
    single_param = None
    current_token = 0
    for layer in cc.layers:
        if isinstance(layer, (TorchSharedCPTLayer, TorchSharedSumLayer)):
            param = layer.weight
            if param.num_folds > 1:
                logging.info(f"Sharing layer {layer} with fold {param.num_folds}")
                layer.weight = copy_parameter(param, new_fold=patch_length)
                num_shared += 1
            elif param.num_folds == 1 and layer.num_output_units != 1:
                # Single fold means it's a weight in the latent space
                current_token += 1
                if current_token == patch_length - 1:
                    single_param = None
                if single_param is None:
                    param = layer.weight
                    single_param = copy_parameter(param, new_fold=1)

                layer.weight = single_param
        elif isinstance(layer, TorchSharedCategoricalLayer):
            layer.probs = copy_parameter(layer.probs, new_fold=patch_length)
    return num_shared


def build_new_fold_idx(nodes, in_nodes, new_fold: int):
    in_fold_idx = dict()
    out_fold_idx = []
    node_idx = {node: idx for idx, node in enumerate(nodes)}
    for inp, outs in in_nodes.items():
        in_fold_idx[node_idx[inp]] = []
        if outs is not None and len(outs) > 0:
            assert len(outs) == 1, "Should be only one input for this parameters"

            for in_fold in range(new_fold):
                in_fold_idx[node_idx[inp]].append([(node_idx[outs[0]], in_fold)])
    for in_fold in range(new_fold):
        out_fold_idx.extend([(node_idx[nodes[-1]], int(in_fold))])
    return FoldIndexInfo(
        in_fold_idx=in_fold_idx,
        out_fold_idx=out_fold_idx,
        ordering=nodes,
    )


def copy_parameter(graph: TorchParameter, new_fold: int) -> TorchParameter:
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
        config["num_folds"] = new_fold
        if isinstance(n, TorchTensorParameter):
            shape = config.pop("shape")
            new_param = instance(*shape, **config)
            new_param._ptensor = torch.nn.Parameter(torch.zeros((new_fold, *shape)))

        elif isinstance(n, TorchUnaryParameterOp):
            config["in_shape"] = shape

            new_param = instance(**config)
        else:
            raise Exception(f"No copy implementation for parameter type: {instance}")
        new_param_nodes.append(new_param)
        copy_map[n] = new_param
        inputs = [copy_map[in_node] for in_node in graph.node_inputs(n)]
        if len(inputs) > 0:
            in_nodes[new_param] = inputs
        else:
            in_nodes[new_param] = []
    outputs = [copy_map[out_node] for out_node in graph.outputs]
    parameter = TorchParameter(
        modules=new_param_nodes,
        in_modules=in_nodes,
        outputs=outputs,
        fold_idx_info=build_new_fold_idx(new_param_nodes, in_nodes, new_fold)
        if new_fold > 1
        else None,
    )
    return parameter


def _fold_map(num_folds: int, param_folds: int, device: str) -> torch.Tensor:
    """Create a mapping between the data fold and the parameter fold.

    For example, if the parameter is shared for two patches, there should
    be twice as much element in the data fold as in the parameter fold.

    Args:
        num_folds: Number of fold of the layer (from the data it receives)
        param_folds: Number of fold for the parameter
        device: Torch device for the mapping

    Returns:
        Mapping as a torch tensor

    Raises:
        ValueError: Raised when the number of fold in the layer is not divisible
            by the number of fold in the parameter

    """
    if param_folds == num_folds:
        return torch.arange(num_folds, device=device)
    if num_folds % param_folds != 0:
        raise ValueError(
            f"Cannot share: num_folds={num_folds} is not a multiple of param_folds={param_folds}"
        )
    return torch.arange(num_folds, device=device) % param_folds


class TorchSharedCategoricalLayer(TorchCategoricalLayer):
    """Extension of the Categorical layer to support patch sharing."""

    def log_unnormalized_likelihood(self, x: Tensor) -> Tensor:
        """Compute the log unnormalized likelihood of the input data.

        Args:
            x: Input data

        Returns:
            Log unnormalized likelihood

        """
        if x.is_floating_point():
            x = x.long()  # The input to Categorical should be discrete
        # x: (F, B, 1) -> (F, B)
        x = x.squeeze(dim=2)
        # logits: (S, K, N)
        if self.logits is None:
            assert self.probs is not None
            logits = torch.log(self.probs())
        else:
            logits = self.logits()
        # Simulate that we get the correct parameter shape:
        idx_fold = _fold_map(self.num_folds, logits.shape[0], device=logits.device)

        x = logits[idx_fold[:, None], :, x]
        return x


class TorchSharedSumLayer(TorchSumLayer):
    """Extension of the Sum layer to support patch sharing."""

    def forward(self, x: Tensor) -> Tensor:
        """Compute weighted sum."""
        # x: (F, H, B, Ki) -> (F, B, H * Ki)
        # weight: (F, Ko, H * Ki)
        x = x.permute(0, 2, 1, 3).flatten(start_dim=2)
        weight = self.weight()
        share_fold = weight.shape[0]
        final_fold = x.shape[0]

        assert share_fold <= final_fold, (
            f"Parameter fold ({share_fold}) is bigger than input fold ({final_fold})"
        )

        if share_fold < final_fold:
            assert final_fold % share_fold == 0, (
                f"Cannot share parameter with fold {share_fold} for an input with fold {final_fold}"
            )
            num_shares = final_fold // share_fold
            x = x.view(num_shares, share_fold, x.shape[1], x.shape[2])
            out = self.semiring.einsum(
                "sfbi,foi->sfbo", inputs=(x,), operands=(weight,), dim=-1, keepdim=True
            ).flatten(0, 1)  # shape (F, B, K_o)
        else:
            out = self.semiring.einsum(
                "fbi,foi->fbo", inputs=(x,), operands=(weight,), dim=-1, keepdim=True
            )
        return out

    @torch.no_grad()
    def sample(
        self, x: Tensor, ev_score: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        # F = Fold, H = Arity, Ki = Input Dim, Ko = Output Dim, B = Batch size, E = Evidence size, D = Data dim
        # x:        (F, H, Ki, B, E?, D)
        # ev_score: (F, H, Ki, B, E)
        # weight:   (F, Ko, H * Ki)
        weight = self.weight()
        idx_fold = _fold_map(x.shape[0], weight.shape[0], device=weight.device)
        weight = weight[idx_fold]
        if ev_score is not None:
            # The ev_score is repeated for all B, so just pick the first
            # Replace observations (samples) with 1s (in the semiring space)
            score = ev_score.select(3, 0).masked_fill(
                ev_score.select(3, 0).isnan(), self.semiring.multiplicative_identity
            )
            score = score.movedim(-1, 1).flatten(start_dim=2)
            weight = self.semiring.map_from(weight, SumProductSemiring)
            weight = self.semiring.mul(weight.unsqueeze(2), score.unsqueeze(1))
            score = self.semiring.sum(weight, dim=-1, keepdim=True)
            weight = self.semiring.div(weight, score)
            weight = SumProductSemiring.map_from(weight, self.semiring)

        negative = torch.any(weight < 0.0)
        normalized = torch.allclose(
            torch.sum(weight, dim=-1), torch.ones(1, device=weight.device)
        )
        if negative or not normalized:
            raise TypeError(
                "Sampling in sum layers only works with positive weights summing to 1"
            )

        # x: (F, H, Ki, B, E?, D) -> (F, H * Ki, B, E?, D)
        x = x.flatten(1, 2)

        num_samples = x.shape[2]
        d = x.shape[-1]

        # mixing_distribution: (F, Ko, E?, H * Ki)
        mixing_distribution = torch.distributions.Categorical(probs=weight)

        # mixing_samples: (B, F, Ko, E?) -> (F, Ko, E?, B)
        mixing_samples = mixing_distribution.sample((num_samples,))
        mixing_samples = mixing_samples.movedim(0, 2)

        # mixing_indices: (F, Ko, E?, B, D)
        mixing_indices = mixing_samples.unsqueeze(-1).repeat(
            [1] * len(mixing_samples.shape) + [d]
        )

        # x: (F, E?, Ko, B, D)
        # x: (F, Ko, B, E?, D)
        x = torch.gather(x, dim=1, index=mixing_indices)

        # (F, Ko, E, D)
        if ev_score is not None:
            ev_mask = (~ev_score.flatten(1, 2).isnan()).any(dim=1, keepdim=True)
            ev_score = score.movedim(-1, -2).expand_as(x[..., 0])
            ev_score[~ev_mask.expand_as(ev_score)] = torch.nan

        return x, ev_score, mixing_samples


class TorchSharedCPTLayer(TorchCPTLayer):
    """Extenstion of the CPT layer to support patch sharing."""

    def forward(self, x: Tensor) -> Tensor:
        """Compute the full CP-T operation."""
        # x: (F, H, B, Ki) -> (F, B, Ki)
        x = self.semiring.prod(x, dim=1, keepdim=False)
        # weight: (F, Ko, Ki)
        weight = self.weight()
        share_fold = weight.shape[0]
        final_fold = x.shape[0]

        assert share_fold <= final_fold, (
            f"Parameter fold ({share_fold}) is bigger than input fold ({final_fold})"
        )

        if share_fold < final_fold:
            assert final_fold % share_fold == 0, (
                f"Cannot share parameter with fold {share_fold} for an input with fold {final_fold}"
            )
            num_shares = final_fold // share_fold
            x = x.view(num_shares, share_fold, x.shape[1], x.shape[2])
            out = self.semiring.einsum(
                "sfbi,foi->sfbo", inputs=(x,), operands=(weight,), dim=-1, keepdim=True
            ).flatten(0, 1)  # shape (F, B, K_o)
        else:
            out = self.semiring.einsum(
                "fbi,foi->fbo", inputs=(x,), operands=(weight,), dim=-1, keepdim=True
            )
        return out

    @torch.no_grad()
    def sample(
        self, x: Tensor, ev_score: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        # x: (F, H, K, B, E?, D)
        x = self.semiring.prod(x, dim=1)  # (F, K, B, E?, D)

        weight = self.weight()
        idx_fold = _fold_map(x.shape[0], weight.shape[0], device=weight.device)
        weight = weight[idx_fold]
        if ev_score is not None:
            ev_mask = (~ev_score.isnan()).any(dim=1)
            ev_score = self.semiring.prod(
                ev_score.nan_to_num(self.semiring.multiplicative_identity), dim=1
            )
            ev_score[~ev_mask.expand_as(ev_score)] = torch.nan

            # The ev_score is repeated for all B, so just pick the first
            score = ev_score.select(2, 0).masked_fill(
                ~ev_mask.select(2, 0), self.semiring.multiplicative_identity
            )
            score = score.movedim(-1, 1).flatten(start_dim=2)
            weight = self.semiring.map_from(weight, SumProductSemiring)
            weight = self.semiring.mul(weight.unsqueeze(2), score.unsqueeze(1))
            score = self.semiring.sum(weight, dim=-1, keepdim=True)
            weight = self.semiring.div(weight, score)
            weight = SumProductSemiring.map_from(weight, self.semiring)

        negative = torch.any(weight < 0.0)
        if negative:
            raise ValueError("Sampling only works with positive weights")
        normalized = torch.allclose(
            torch.sum(weight, dim=-1), torch.ones(1, device=weight.device)
        )
        if not normalized:
            raise ValueError("Sampling only works with a normalized parametrization")

        num_samples = x.shape[2]
        d = x.shape[-1]

        # mixing_distribution: (F, O, K)
        mixing_distribution = torch.distributions.Categorical(probs=weight)
        mixing_samples = mixing_distribution.sample((num_samples,))
        mixing_samples = mixing_samples.movedim(0, 2)
        mixing_indices = mixing_samples.unsqueeze(-1).repeat(
            [1] * len(mixing_samples.shape) + [d]
        )

        x = torch.gather(x, dim=1, index=mixing_indices)
        if ev_score is not None:
            ev_mask = (~ev_score.isnan()).any(dim=1, keepdim=True)
            ev_score = score.movedim(-1, -2).expand_as(x[..., 0])
            ev_score[~ev_mask.expand_as(ev_score)] = torch.nan

        return x, ev_score, mixing_samples


def compile_categorical(
    compiler: TorchCompiler, sl: CategoricalLayer
) -> TorchSharedCategoricalLayer:
    """Compile symbolic categorical to our new shared layers.

    Args:
        compiler: Current cirkit compiler
        sl: Symbolic categorical layer

    Returns:
        The compiled layer

    """
    # Reuse default compilation logic but instantiate your subclass
    if sl.logits is None:
        probs = compiler.compile_parameter(sl.probs)
        logits = None
    else:
        logits = compiler.compile_parameter(sl.logits)
        probs = None
    return TorchSharedCategoricalLayer(
        torch.tensor(tuple(sl.scope)),
        sl.num_output_units,
        num_categories=sl.num_categories,
        probs=probs,
        logits=logits,
        semiring=compiler.semiring,
    )


def compile_sum(compiler: TorchCompiler, sl: SumLayer) -> TorchSharedSumLayer:
    """Compile symbolic sum to our new shared layer.

    Args:
        compiler: Current cirkit compiler
        sl: Symbolic sum layer

    Returns:
        Compiled sum layer

    """
    # Reuse default compilation logic but instantiate your subclass
    weight = compiler.compile_parameter(sl.weight)
    return TorchSharedSumLayer(
        sl.num_input_units,
        sl.num_output_units,
        arity=sl.arity,
        weight=weight,
        semiring=compiler.semiring,
    )


def apply_candecomp(
    compiler: TorchCompiler, match: LayerOptMatch
) -> tuple[TorchCPTLayer]:
    """Fuse Hadamard and Sum together with our new CP-T layer.

    Args:
        compiler: Current cirkit compiler
        match: Match object containing references to the Hadamard and Sum

    Returns:
        Compiled CPT layer

    """
    dense = match.entries[0]
    hadamard = match.entries[1]
    cpt = TorchSharedCPTLayer(
        hadamard.num_input_units,
        dense.num_output_units,
        hadamard.arity,
        weight=dense.weight,
        semiring=compiler.semiring,
    )
    return (cpt,)


def get_custom_context(fold: bool, optimize: bool, semiring: str) -> PipelineContext:
    """Create compilation context replacing cirkit layers with ours.

    Args:
        fold: Wether to enable folding
        optimize: Wether to optimize the graph
        semiring: Semiring to use ("sum-product", "lse-sum", etc.)

    Returns:
        PipelineContext object

    """
    ctx = PipelineContext(
        backend="torch", fold=fold, optimize=optimize, semiring=semiring
    )
    ctx._compiler.add_layer_rule(compile_categorical)
    ctx._compiler.add_layer_rule(compile_sum)
    ctx._compiler.retrieve_layer_optimization_registry("fuse").add_rule(
        apply_candecomp, signature=CandecompPattern
    )

    return ctx
