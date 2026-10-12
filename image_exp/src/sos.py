"""Wrapper for Sum of Square circuits."""

import cirkit.symbolic.functional as SF
import torch
from cirkit.pipeline import PipelineContext
from cirkit.pipeline import compile as cirkit_compile
from cirkit.symbolic.circuit import Circuit
from torch import Tensor, nn


class SumOfSquare(nn.Module):
    """Sum of square module.

    Attributes:
        num_squares: Number of circuits
        symbolic_circuits_list: List of symbolic circuits
        symbolic_circuit: Symbolic circuit representing the concatenation of the circuits
        symbolic_integrate_func: Symbolic circuit representing the integral of the circuit

    """

    def __init__(self, circuits: list[Circuit]) -> None:
        """Initialize pipeline and create final circuit.

        Args:
            circuits: List of symbolic circuit used to build the final SOS

        """
        super().__init__()
        self.num_squares = len(circuits)
        self.symbolic_circuits_list = circuits
        self.symbolic_circuit = SF.concatenate(self.symbolic_circuits_list)
        self._pipeline = PipelineContext(
            backend="torch",
            semiring="complex-lse-sum",
            fold=True,
            optimize=True,
        )
        sym_sq_circuits = [
            (SF.multiply(SF.conjugate(sc), sc) if complex else SF.multiply(sc, sc))
            for sc in self.symbolic_circuits_list
        ]
        sym_sq_circuit = SF.concatenate(sym_sq_circuits)
        self.symbolic_integrate_func = SF.integrate(sym_sq_circuit)
        with self._pipeline:
            self.circuit = cirkit_compile(self.symbolic_circuit)
            self.integrate_func = cirkit_compile(self.symbolic_integrate_func)

        self.register_buffer(
            "_mixing_log_weight", -torch.log(torch.tensor(self.num_squares))
        )

    def forward(self, x: Tensor) -> Tensor:
        """Compute log likelihood of data.

        Args:
            x: data

        Returns:
            Log likelihood

        """
        return self.log_likelihood(x)

    def log_likelihood(self, x: Tensor) -> Tensor:
        """Compute log likelihood of data.

        Args:
            x: data

        Returns:
            Log likelihood

        """
        log_z = self.log_partition()
        log_score = self.log_score(x)
        return log_score - log_z

    def log_partition(self) -> Tensor:
        """Compute the log of the partition function.

        Returns:
            log partition value

        """
        log_z = self.integrate_func().real
        return torch.logsumexp(self._mixing_log_weight + log_z, dim=0)

    def log_score(self, x: Tensor) -> Tensor:
        """Compute unnormalized log score.

        Args:
            x: data

        Returns:
            Log score

        """
        log_score = 2.0 * self.circuit(x).real
        return torch.logsumexp(self._mixing_log_weight + log_score, dim=1)
