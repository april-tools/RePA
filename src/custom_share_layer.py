"""Custom layers allowing patch parameter sharing."""

import torch
from cirkit.backend.torch.compiler import TorchCompiler
from cirkit.backend.torch.layers.inner import TorchSumLayer
from cirkit.backend.torch.layers.input import TorchCategoricalLayer
from cirkit.backend.torch.layers.optimized import TorchCPTLayer
from cirkit.backend.torch.optimization.layers import CandecompPattern
from cirkit.backend.torch.optimization.registry import LayerOptMatch
from cirkit.pipeline import PipelineContext
from cirkit.symbolic.layers import CategoricalLayer, SumLayer
from torch import Tensor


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
