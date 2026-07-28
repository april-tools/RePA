"""Implementation of the Expectation Maximization optimizer for Cirkit."""

import logging
from collections.abc import Callable, Iterable

import torch
from cirkit.backend.torch.circuits import TorchCircuit
from cirkit.backend.torch.graph.modules import TorchModuleT
from cirkit.backend.torch.layers import (
    TorchCategoricalLayer,
    TorchCPTLayer,
    TorchHadamardLayer,
    TorchInputLayer,
    TorchSumLayer,
)
from torch.optim.optimizer import Optimizer

from src.monarch_layer import (
    TorchCPTMonarchLayer,
    TorchMonarchLayer,
)


def normalize_weight(circuit: TorchCircuit):
    """Normalize raw weight to sum to one along the last dimension.

    This ensure that sums stays convex and categorical layers are probs

    Args:
        circuit: Circuit to normalize

    """
    with torch.no_grad():
        for layer in circuit.nodes:
            # Sum layer
            if isinstance(layer, (TorchSumLayer, TorchCPTLayer)):
                weight = list(layer.parameters())[0]
                weight.div_(weight.sum(dim=-1, keepdim=True))
            elif isinstance(layer, TorchCategoricalLayer):
                probs = list(layer.parameters())[0]
                probs.div_(probs.sum(dim=-1, keepdim=True))


def reinit_weight_pyjuice(circuit: TorchCircuit, perturbation: float = 2.0):
    """Use a similar procedure as in PyJuice to init the weight.

    The final weights are also normalized along their last dimension (convex).

    Args:
        circuit: Circuit to initialize
        perturbation : Standard deviation of the gaussian

    """
    logging.info("initing weight with Pyjuice initialization")
    with torch.no_grad():
        for layer in circuit.nodes:
            # Sum layer
            if isinstance(layer, (TorchSumLayer, TorchCPTLayer)):
                weight = list(layer.parameters())[0]
                weight.data = torch.exp(torch.rand(weight.shape) * -perturbation)
                weight.div_(weight.sum(dim=-1, keepdim=True))
            elif isinstance(layer, TorchCategoricalLayer):
                probs = list(layer.parameters())[0]
                probs.data = torch.exp(torch.rand(probs.shape) * -perturbation)
                probs.div_(probs.sum(dim=-1, keepdim=True))


class TorchCircuitEMOptimizer(Optimizer):
    """EM-style optimizer for a TorchCircuit."""

    def __init__(
        self,
        pc: TorchCircuit,  # TorchCircuit instance
        params: Iterable[torch.nn.Parameter],
        lr: float = 1.0,
        alpha: float = 1e-8,
        grad_acc: int = 0,
    ):
        """Initialize the optimizer.

        Args:
            pc: Circuit to optimize
            params: Parameters of the circuit
            lr: Step size for minibatch EM
            alpha: Pseudo count
            grad_acc: Number of step to accumulate before update

        Raises:
            ValueError: Raised when lr is not between 0 and 1

        """
        if not 0.0 <= lr <= 1.0:
            raise ValueError("lr must be in [0,1]")
        defaults = dict(lr=lr, alpha=alpha)
        super().__init__(params, defaults)
        self.pc = pc
        self._log_likelihoods = {}
        self._accumulator_categorical = {}
        self.grad_acc = max(1, grad_acc)
        self._current_acc_step = 0

    def log_likelihood(self, batch: torch.Tensor) -> torch.Tensor:
        """Compute the log likelihood of the circuit.

        We use this function to make sure we retain the gradient
        of the input layer.

        Args:
            batch: Input data

        Returns:
            Log likelihood

        """
        return self.pc.evaluate(batch, module_fn=self.em_forward)

    def em_forward(self, layer: TorchModuleT, *inputs: torch.Tensor) -> torch.Tensor:
        """Modify the log likelihood computation to retain input gradients.

        Args:
            layer: Current layer
            *inputs: List of values provided by the AddressBook

        Returns:
            Layer's output.

        """
        # record per-layer outputs (assumes log-semiring on input layer)
        if isinstance(layer, TorchInputLayer):
            inputs = inputs[0]
            output = layer(inputs)

            if list(layer.parameters())[0].requires_grad:
                output.retain_grad()
            self._log_likelihoods[layer] = (inputs, output)
        else:
            output = layer(*inputs)
        return output

    @torch.no_grad()
    def em_backward(self, layer: torch.nn.Module):
        """Compute EM update and apply if enough steps are accumulated.

        Args:
            layer: Current layer

        Raises:
            NotImplementedError: Raised if the current layer type does not
                have an implemented EM update

        """
        lr = self.param_groups[0]["lr"]
        alpha = self.param_groups[0]["alpha"]

        if len(self._log_likelihoods) == 0:
            return

        if isinstance(layer, (TorchSumLayer, TorchCPTLayer)):
            if self.grad_acc == self._current_acc_step:
                weight = list(layer.parameters())[0]

                if not weight.requires_grad:
                    return
                weight_grad = weight.grad.clamp(0.0)
                unn_exp_weight = weight * weight_grad
                exp_weight = (unn_exp_weight + alpha / weight.shape[-1]) / (
                    unn_exp_weight.sum(dim=-1, keepdim=True) + alpha
                )

                weight.data.lerp_(exp_weight, weight=lr)

        elif isinstance(layer, (TorchMonarchLayer, TorchCPTMonarchLayer)):
            if self.grad_acc == self._current_acc_step:
                weight_in = layer.weight_in.nodes[0]._ptensor
                weight_out = layer.weight_out.nodes[0]._ptensor

                if weight_in.requires_grad:
                    weight_grad = weight_in.grad.clamp(0.0)
                    unn_exp_weight = weight_in * weight_grad
                    exp_weight = (unn_exp_weight + alpha / weight_in.shape[-1]) / (
                        unn_exp_weight.sum(dim=-1, keepdim=True) + alpha
                    )

                    weight_in.data.lerp_(exp_weight, weight=lr)

                if weight_out.requires_grad:
                    weight_grad = weight_out.grad.clamp(0.0)
                    unn_exp_weight = weight_out * weight_grad
                    exp_weight = (unn_exp_weight + alpha / weight_out.shape[-1]) / (
                        unn_exp_weight.sum(dim=-1, keepdim=True) + alpha
                    )

                    weight_out.data.lerp_(exp_weight, weight=lr)

        elif isinstance(layer, TorchCategoricalLayer):
            probs = list(layer.parameters())[0]
            if not probs.requires_grad:
                return
            # Compute current step
            ins, pl = self._log_likelihoods[layer]  # (B, K) or (B,)
            pl = pl.grad.clamp(0.0)
            suff_stats = (
                torch.nn.functional.one_hot(
                    ins.long(), num_classes=layer.num_categories
                )
                .squeeze(2)
                .type(pl.type())
            )

            if probs.shape[0] != pl.shape[0]:
                share_fold = probs.shape[0]
                num_shares = pl.shape[0] // share_fold

                B, K = pl.shape[1], pl.shape[2]
                pl = (
                    pl.reshape(num_shares, share_fold, B, K)
                    .permute(1, 0, 2, 3)
                    .reshape(share_fold, num_shares * B, K)
                )

                suff_stats = (
                    suff_stats.reshape(num_shares, share_fold, B, -1)
                    .permute(1, 0, 2, 3)
                    .reshape(share_fold, num_shares * B, -1)
                )

            numerator = torch.einsum("ilj, ilk->ijk", pl, suff_stats)
            denominator = pl.sum(dim=1)

            if layer in self._accumulator_categorical:
                num, den = self._accumulator_categorical[layer]
                numerator = numerator.detach() + num
                denominator = denominator.detach() + den
            self._accumulator_categorical[layer] = (numerator, denominator)

            if self.grad_acc == self._current_acc_step:
                exp_params = (numerator + alpha / layer.num_categories) / (
                    denominator + alpha
                ).unsqueeze(-1)
                probs.data.lerp_(exp_params, weight=lr)
                if not ((probs.sum(dim=-1) - 1) < 0.0001).all():
                    import pdb

                    pdb.set_trace()

        elif isinstance(layer, TorchHadamardLayer):
            # no-op or custom handling if needed
            pass
        else:
            raise NotImplementedError(f"EM update not implemented for {type(layer)}")

    def step(self, closure: Callable | None = None):
        """Compute the EM update on the full circuit.

        We do a step only if we reached the targeted update accumulation
        Args:
            closure: A closure that reevaluates the model and returns the loss.
                Could probably be removed from the logic.
        """
        if closure is not None:
            closure()
        self._current_acc_step += 1
        for module in self.pc.topological_ordering():
            self.em_backward(module)

        self._log_likelihoods.clear()
        if self.grad_acc == 0 or self._current_acc_step == self.grad_acc:
            self.pc.zero_grad()
            self._current_acc_step = 0
            self._accumulator_categorical.clear()

    def zero_grad(self, set_to_none: bool = True):
        """Do nothing."""
        pass
