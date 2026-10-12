"""Implementation of Monarch for cirkit."""

from collections.abc import Sequence
from math import sqrt
from typing import Any

import torch
from cirkit.backend.torch.compiler import TorchCompiler
from cirkit.backend.torch.layers import (
    TorchHadamardLayer,
    TorchInnerLayer,
    TorchLayer,
)
from cirkit.backend.torch.optimization.registry import (
    LayerOptMatch,
    LayerOptPatternDefn,
    ParameterOptPattern,
)
from cirkit.backend.torch.parameters.parameter import TorchParameter
from cirkit.pipeline import PipelineContext
from cirkit.symbolic.layers import SumLayer, TensorParameter
from cirkit.symbolic.parameters import MixingWeightParameter, Parameter
from torch import Tensor

from src.custom_share_layer import compile_sum


class TorchMonarchLayer(TorchInnerLayer):
    """The Monarch layer torch implementation. Compatible with parameter sharing."""

    def __init__(
        self,
        num_input_units: int,
        num_output_units: int,
        arity: int = 1,
        *,
        weight_in: TorchParameter,
        weight_out: TorchParameter,
        semiring=None,
        num_folds: int = 1,
    ):
        r"""Initialize a two factor Monarch layer.

        Args:
            num_input_units: The number of input units.
            num_output_units: The number of output units.
            arity: The arity of the layer.
            weight_in: The weight parameter applied to the input (first factor)
            weight_out: The weight parameter applied to the intermediary tensor (second factor)
            semiring: The evaluation semiring.
                Defaults to [SumProductSemiring][cirkit.backend.torch.semiring.SumProductSemiring].
            num_folds: The number of channels.

        Raises:
            ValueError: If the arity is not a positive integer.
            ValueError: If the arity, the number of input and output units are incompatible with the
                shape of the weight parameter.

        """
        self.monarch_factor = 2
        if arity < 1:
            raise ValueError("The arity must be a positive integer")
        super().__init__(
            num_input_units,
            num_output_units,
            arity=arity,
            semiring=semiring,
            num_folds=num_folds,
        )
        self.weight_in = weight_in
        self.weight_out = weight_out
        self.size_in = int(sqrt(num_input_units))

    @property
    def config(self) -> dict[str, int]:
        """Return the configuration of the layer.

        Returns:
            configuration dictionnary

        """
        return {
            "num_input_units": self.num_input_units,
            "num_output_units": self.num_output_units,
            "arity": self.arity,
        }

    @property
    def params(self) -> dict[str, TorchParameter]:
        """Return the layer's parameters.

        Returns:
            Dictionnary of parameters

        """
        return {"weight_in": self.weight_in, "weight_out": self.weight_out}

    def forward(self, x: Tensor) -> Tensor:
        """Apply the weighted sum with the two factor Monarch matrix to the data.

        Args:
            x: Input data

        Returns:
           Result of the weighted sum

        """
        # x: (F, H, B, Ki) -> (F, B, H * Ki)
        # weight: (F, Ko, H * Ki)
        x = x.permute(0, 2, 1, 3).flatten(start_dim=2)
        weight_in = self.weight_in()
        weight_out = self.weight_out()
        share_fold = weight_in.shape[0]
        final_fold = x.shape[0]

        assert share_fold <= final_fold, (
            f"Parameter fold ({share_fold}) is bigger than input fold ({final_fold})"
        )

        if share_fold < final_fold:
            assert final_fold % share_fold == 0, (
                f"Cannot share parameter with fold {share_fold} for an input with fold {final_fold}"
            )
            num_shares = final_fold // share_fold
            x = x.view(num_shares, share_fold, x.shape[1], self.size_in, self.size_in)
            out = self.semiring.einsum(
                "sfbij,fkij->sfbkj",
                inputs=(x,),
                operands=(weight_in,),
                dim=-2,
                keepdim=True,
            )
            out = (
                self.semiring.einsum(
                    "sfbkj,fljk->sfbkl",
                    inputs=(out,),
                    operands=(weight_out,),
                    dim=-1,
                    keepdim=True,
                )
                .flatten(2, 3)
                .flatten(0, 1)
            )
        else:
            x = x.view(final_fold, x.shape[1], self.size_in, self.size_in)
            out = self.semiring.einsum(
                "fbij,fkij->fbkj",
                inputs=(x,),
                operands=(weight_in,),
                dim=-2,
                keepdim=True,
            )
            out = self.semiring.einsum(
                "fbkj,fljk->fbkl",
                inputs=(out,),
                operands=(weight_out,),
                dim=-1,
                keepdim=True,
            ).flatten(2, 3)
        return out


class TorchCPTMonarchLayer(TorchInnerLayer):
    """The Monarch CP-T torch implementation. Compatible with parameter sharing."""

    def __init__(
        self,
        num_input_units: int,
        num_output_units: int,
        arity: int = 1,
        *,
        weight_in: TorchParameter,
        weight_out: TorchParameter,
        semiring=None,
        num_folds: int = 1,
    ):
        r"""Initialize a sum layer.

        Args:
            num_input_units: The number of input units.
            num_output_units: The number of output units.
            arity: The arity of the layer.
            weight_in: The weight parameter applied to the input (first factor)
            weight_out: The weight parameter applied to the intermediary tensor (second factor)
            semiring: The evaluation semiring.
                Defaults to [SumProductSemiring][cirkit.backend.torch.semiring.SumProductSemiring].
            num_folds: The number of channels.

        Raises:
            ValueError: If the arity is not a positive integer.
            ValueError: If the arity, the number of input and output units are incompatible with the
                shape of the weight parameter.

        """
        self.monarch_factor = 2
        if arity < 1:
            raise ValueError("The arity must be a positive integer")
        super().__init__(
            num_input_units,
            num_output_units,
            arity=arity,
            semiring=semiring,
            num_folds=num_folds,
        )
        self.weight_in = weight_in
        self.weight_out = weight_out
        self.size_in = int(sqrt(num_input_units))

    @property
    def config(self) -> dict[str, int]:
        """Return the configuration of the layer.

        Returns:
            configuration dictionnary

        """
        return {
            "num_input_units": self.num_input_units,
            "num_output_units": self.num_output_units,
            "arity": self.arity,
        }

    @property
    def params(self) -> dict[str, TorchParameter]:
        """Return the layer's parameters.

        Returns:
            Dictionnary of parameters

        """
        return {"weight_in": self.weight_in, "weight_out": self.weight_out}

    @torch.compile()
    def forward(self, x: Tensor) -> Tensor:
        """Apply a CP-T sum-product using the two factor Monarch matrix.

        Args:
            x: Input data

        Returns:
           Result of the weighted sum

        """
        x = self.semiring.prod(x, dim=1, keepdim=False)
        # x: (F, H, B, Ki) -> (F, B, H * Ki)
        # weight: (F, Ko, H * Ki)
        weight_in = self.weight_in()
        weight_out = self.weight_out()
        share_fold = weight_in.shape[0]
        final_fold, batch, _ = x.shape

        assert share_fold <= final_fold, (
            f"Parameter fold ({share_fold}) is bigger than input fold ({final_fold})"
        )

        if share_fold < final_fold:
            assert final_fold % share_fold == 0, (
                f"Cannot share parameter with fold {share_fold} for an input with fold {final_fold}"
            )
            num_shares = final_fold // share_fold
            x = x.view(num_shares, share_fold, batch, self.size_in, self.size_in)
            out = self.semiring.einsum(
                "sfbij,fkij->sfbkj",
                inputs=(x,),
                operands=(weight_in,),
                dim=-2,
                keepdim=True,
            )
            out = self.semiring.einsum(
                "sfbkj,fljk->sfbkl",
                inputs=(out,),
                operands=(weight_out,),
                dim=-1,
                keepdim=True,
            ).reshape(final_fold, batch, -1)
        else:
            x = x.view(final_fold, x.shape[1], self.size_in, self.size_in)
            out = self.semiring.einsum(
                "fbij,fkij->fbkj",
                inputs=(x,),
                operands=(weight_in,),
                dim=-2,
                keepdim=True,
            )
            out = self.semiring.einsum(
                "fbkj,fljk->fbkl",
                inputs=(out,),
                operands=(weight_out,),
                dim=-1,
                keepdim=True,
            ).flatten(2, 3)
        return out


def get_weight_shape(
    input_unit: int, output_unit: int
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return the shape of the two factors of the Monarch matrix.

    Args:
        input_unit: Number of input units
        output_unit: Number of output units

    Returns:
        Shape of the first factor, shape of the second factor

    """
    in_shape = (output_unit, input_unit, input_unit)
    out_shape = (output_unit, input_unit, output_unit)

    return in_shape, out_shape


def sum_to_monarch(
    sl: SumLayer, change_num_unit: bool = True
) -> tuple[SumLayer, Parameter, Parameter]:
    """Build parameters for a Monarch layer that replace a sum layer.

    Args:
        sl: Sum layer to replace
        change_num_unit: Wether the number of output unit should be kept the same.
            in which case the number of inner unit needs to be the square root of
            the current number.

    Returns:
        Modified sum layers, first factor parameter, second factor parameter

    """
    from copy import copy
    from math import sqrt

    # Reuse default compilation logic but instantiate your subclass
    if change_num_unit:
        monarch_input_unit = int(sqrt(sl.num_input_units))
        monarch_output_unit = int(sqrt(sl.num_output_units))
    else:
        monarch_input_unit = sl.num_input_units
        monarch_output_unit = sl.num_output_units
    in_shape, out_shape = get_weight_shape(monarch_input_unit, monarch_output_unit)

    def change_shape(new_shape: tuple[int, int, int]):
        """Create a closure to change the shape of a parameter graph.

        Args:
            new_shape: New shape

        Returns:
            Closure that can be apply to each node of the graph.

        """

        def _change_shape(node):
            """Change the shape of a node.

            Args:
                node : parameter graph's node

            Returns:
                New node

            """
            if isinstance(node, TensorParameter):
                new_node = TensorParameter(
                    *new_shape,
                    initializer=node.initializer,
                    learnable=node.learnable,
                    dtype=node.dtype,
                )
            else:
                new_node = copy(node)
                new_node._in_shapes = (new_shape,)

            return new_node

        return _change_shape

    weight_in = sl.weight._process_nodes(change_shape(in_shape))

    weight_out = sl.weight._process_nodes(change_shape(out_shape))

    return sl, weight_in, weight_out


def compile_monarch_factory(change_num_units: bool = True):
    """Create a closure defining the compilation process for a monarch layer.

    Args:
        change_num_unit: Wether the number of output unit should be kept the same.
            in which case the number of inner unit needs to be the square root of
            the current number.

    Returns:
        Closure used by Cirkit's compiler

    """

    def compile_monarch(compiler: TorchCompiler, sl: SumLayer) -> TorchMonarchLayer:
        if isinstance(sl.weight.nodes[-1], MixingWeightParameter):
            return compile_sum(compiler, sl)
        else:
            sl, weight_in, weight_out = sum_to_monarch(sl, change_num_units)
            weight_in = compiler.compile_parameter(weight_in)
            weight_out = compiler.compile_parameter(weight_out)
            return TorchMonarchLayer(
                sl.num_input_units,
                sl.num_output_units,
                arity=sl.arity,
                weight_in=weight_in,
                weight_out=weight_out,
                semiring=compiler.semiring,
            )

    return compile_monarch


class MonarchCandecompPattern(LayerOptPatternDefn):
    """Detect combinations of Hadamard and Monarch layer to merge as CP-T layers."""

    @classmethod
    def is_output(cls) -> bool:
        return False

    @classmethod
    def entries(cls) -> Sequence[type[TorchLayer]]:
        return [TorchMonarchLayer, TorchHadamardLayer]

    @classmethod
    def sub_patterns(cls) -> Sequence[dict[str, ParameterOptPattern]]:
        return [{} for _ in cls.entries()]

    @classmethod
    def config_patterns(cls) -> list[dict[str, Any]]:
        return [{"arity": 1}, {}]


def apply_candecomp_monarch(
    compiler: TorchCompiler, match: LayerOptMatch
) -> tuple[TorchCPTMonarchLayer]:
    """Create a Monarch CP-T layer from a Hadamard and Monarch layers.

    Args:
        compiler: The current compiler instance
        match: The match containing the hadamard and monarch layers references

    Returns:
        The compiled layer

    """
    monarch = match.entries[0]
    hadamard = match.entries[1]

    cpt = TorchCPTMonarchLayer(
        hadamard.num_input_units,
        monarch.num_output_units,
        hadamard.arity,
        weight_in=monarch.weight_in,
        weight_out=monarch.weight_out,
        semiring=compiler.semiring,
    )
    return (cpt,)


def get_monarch_context(fold: bool, optimize: bool, semiring: str) -> PipelineContext:
    """Return a compilation context that uses Monarch layer in place of Sums.

    Args:
        fold: Wether to fold the graph
        optimize: Wether to apply optimization
        semiring: The semiring to use for computation

    Returns:
        A PipelineContext object

    """
    ctx = PipelineContext(
        backend="torch", fold=fold, optimize=optimize, semiring=semiring
    )
    ctx._compiler.add_layer_rule(compile_monarch_factory(True))
    ctx._compiler.retrieve_layer_optimization_registry("fuse").add_rule(
        apply_candecomp_monarch, signature=MonarchCandecompPattern
    )
    return ctx


def add_monarch_to_context(ctx: PipelineContext) -> PipelineContext:
    """Add the monarch layers to an existing pipeline context.

    Args:
        ctx: Context to modify

    Returns:
        Modified context

    """
    ctx._compiler.add_layer_rule(compile_monarch_factory(False))
    ctx._compiler.retrieve_layer_optimization_registry("fuse").add_rule(
        apply_candecomp_monarch, signature=MonarchCandecompPattern
    )
    return ctx
