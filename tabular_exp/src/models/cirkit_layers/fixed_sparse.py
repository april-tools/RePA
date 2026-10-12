from copy import copy
from typing import Any, Mapping, Sequence

import torch
from cirkit.backend.torch.compiler import TorchCompiler
from cirkit.backend.torch.initializers import InitializerFunc
from cirkit.backend.torch.layers import (
    TorchHadamardLayer,
    TorchLayer,
    TorchSumLayer,
)
from cirkit.backend.torch.layers.inner import TorchInnerLayer, TorchSumLayer
from cirkit.backend.torch.layers.optimized import TorchCPTLayer
from cirkit.backend.torch.optimization.registry import (
    LayerOptMatch,
    LayerOptPatternDefn,
    ParameterOptPattern,
)
from cirkit.backend.torch.parameters.parameter import TorchParameter
from cirkit.pipeline import PipelineContext
from cirkit.symbolic.dtypes import DataType
from cirkit.symbolic.initializers import ElementwiseInitializer
from cirkit.symbolic.layers import SumLayer
from cirkit.symbolic.parameters import Parameter, TensorParameter
from torch import Tensor


class IntUniformInitializer(ElementwiseInitializer):
    """A symbolic uniform initializer, which initializes all the entries of a tensor
    by sampling independently from a univariate uniform distribution."""

    def __init__(self, a: int = 0, b: int = 1) -> None:
        """Initializes a uniform initializer, given minimum and maximum.

        Args:
            a: The minimum.
            b: The maximum.

        Raises:
            ValueError: If the minimum is not strictly less than the maximum.
        """
        if a >= b:
            raise ValueError("The minimum should be strictly less than the maximum")
        self.a = a
        self.b = b

    @property
    def config(self) -> dict[str, Any]:
        return {"a": self.a, "b": self.b}


def compile_int_uniform_initializer(
    compiler: "TorchCompiler", init: IntUniformInitializer
) -> InitializerFunc:
    def _init(tensor):
        # tensor.data = torch.randint(init.a, init.b, tensor.shape)
        tensor.random_(init.a, init.b)

    return _init


class TorchSparseSumLayer(TorchInnerLayer):
    """The Monarch layer torch implementation. Compatible with parameter sharing."""

    def __init__(
        self,
        num_input_units,
        num_output_units,
        sparsity,
        arity=1,
        *,
        weight,
        idx: Tensor,
        semiring=None,
        num_folds=1,
    ):
        if arity < 1:
            raise ValueError("The arity must be a positive integer")
        super().__init__(
            num_input_units,
            num_output_units,
            arity=arity,
            semiring=semiring,
            num_folds=num_folds,
        )
        self.idx = idx
        self.weight = weight
        self.sparsity = sparsity

    def forward(self, x: Tensor) -> Tensor:
        """Compute weighted sum."""
        # x: (F, H, B, Ki) -> (F, B, H * Ki)
        # weight: (F, Ko, H * Ki)
        fold_idx = torch.arange(x.shape[0]).view(x.shape[0], 1, 1)
        x = (
            x.permute(0, 2, 1, 3)
            .flatten(start_dim=2)[fold_idx, :, self.idx()]
            .permute(0, 3, 1, 2)
        )
        weight = self.weight().unsqueeze(1)
        z = self.semiring.mul(x, weight.log())
        out = self.semiring.sum(z, dim=-1, keepdim=False)
        return out

    @property
    def config(self) -> Mapping[str, Any]:
        return {
            "num_input_units": self.num_input_units,
            "num_output_units": self.num_output_units,
            "arity": self.arity,
            "sparsity": self.sparsity,
        }

    @property
    def params(self) -> Mapping[str, TorchParameter]:
        return {"weight": self.weight, "idx": self.idx}


class TorchSparseCPTLayer(TorchInnerLayer):
    """Extenstion of the CPT layer to support patch sharing."""

    def __init__(
        self,
        num_input_units,
        num_output_units,
        sparsity,
        arity=1,
        *,
        weight,
        idx: Tensor,
        semiring=None,
        num_folds=1,
    ):
        if arity < 1:
            raise ValueError("The arity must be a positive integer")
        super().__init__(
            num_input_units,
            num_output_units,
            arity=arity,
            semiring=semiring,
            num_folds=num_folds,
        )
        self.idx = idx
        self.weight = weight
        self.sparsity = sparsity

    def forward(self, x: Tensor) -> Tensor:
        """Compute the full CP-T operation."""
        # x: (F, H, B, Ki) -> (F, B, Ki)
        x = self.semiring.prod(x, dim=1, keepdim=False)
        fold_idx = torch.arange(x.shape[0]).view(x.shape[0], 1, 1)
        x = x[fold_idx, :, self.idx()].permute(0, 3, 1, 2)
        weight = self.weight().unsqueeze(1)

        z = self.semiring.mul(x, weight.log())
        out = self.semiring.sum(z, dim=-1, keepdim=False)
        return out

    @property
    def config(self) -> Mapping[str, Any]:
        return {
            "num_input_units": self.num_input_units,
            "num_output_units": self.num_output_units,
            "arity": self.arity,
            "sparsity": self.sparsity,
        }

    @property
    def params(self) -> Mapping[str, TorchParameter]:
        return {"weight": self.weight, "idx": self.idx}


def change_shape(new_shape: tuple[int, ...]):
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


def get_compile_sum(rank: int):
    def _compile_sum(compiler: TorchCompiler, sl: SumLayer) -> TorchSparseSumLayer:
        """Compile symbolic sum to our new shared layer.

        Args:
            compiler: Current cirkit compiler
            sl: Symbolic sum layer

        Returns:
            Compiled sum layer

        """
        if sl.num_output_units > 1:
            new_shape = (sl.num_output_units, rank)
            # Reuse default compilation logic but instantiate your subclass
            weight = compiler.compile_parameter(
                sl.weight._process_nodes(change_shape(new_shape))
            )
            idx = TensorParameter(
                *new_shape,
                initializer=IntUniformInitializer(0, sl.num_input_units),
                learnable=False,
                dtype=DataType.INTEGER,
            )
            idx_param = Parameter.from_input(idx)
            return TorchSparseSumLayer(
                sl.num_input_units,
                sl.num_output_units,
                sparsity=rank,
                arity=sl.arity,
                weight=weight,
                idx=compiler.compile_parameter(idx_param),
                semiring=compiler.semiring,
            )
        else:
            weight = compiler.compile_parameter(sl.weight)
            return TorchSumLayer(
                sl.num_input_units,
                sl.num_output_units,
                arity=sl.arity,
                weight=weight,
                semiring=compiler.semiring,
            )

    return _compile_sum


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
    cpt = TorchSparseCPTLayer(
        hadamard.num_input_units,
        dense.num_output_units,
        arity=hadamard.arity,
        sparsity=dense.sparsity,
        weight=dense.weight,
        idx=dense.idx,
        semiring=compiler.semiring,
    )
    return (cpt,)


class SparseCandecompPattern(LayerOptPatternDefn):
    """Detect combinations of Hadamard and Sum layer to merge as CP-T layers."""

    @classmethod
    def is_output(cls) -> bool:
        return False

    @classmethod
    def entries(cls) -> Sequence[type[TorchLayer]]:
        return [TorchSparseSumLayer, TorchHadamardLayer]

    @classmethod
    def sub_patterns(cls) -> Sequence[dict[str, ParameterOptPattern]]:
        return [{} for _ in cls.entries()]

    @classmethod
    def config_patterns(cls) -> list[dict[str, Any]]:
        return [{"arity": 1}, {}]


def get_sparse_context(
    fold: bool, optimize: bool, semiring: str, rank: int
) -> PipelineContext:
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
    ctx._compiler.add_layer_rule(get_compile_sum(rank))
    ctx._compiler.add_initializer_rule(compile_int_uniform_initializer)
    ctx._compiler.retrieve_layer_optimization_registry("fuse").add_rule(
        apply_candecomp, signature=SparseCandecompPattern
    )

    return ctx
