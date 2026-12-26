"""SinkhornSolver, entropy-regularized optimal transport."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import ot
from array_type import Float64Array

from .....method import TransportMethod
from ...problem import LinearTransportProblem
from ...solver import LinearTransportSolver
from .parameter import SinkhornParameters


@dataclass(frozen=True)
class SinkhornSolver(LinearTransportSolver):
    """
    Entropy-regularized optimal transport solved by POT's ``ot.sinkhorn``.

    Attributes
    ----------
    parameters : SinkhornParameters
        The parameters driving the solver.
    """

    parameters: SinkhornParameters

    @property
    @override
    def method(self) -> TransportMethod:
        return self.parameters.method

    @property
    @override
    def is_balanced_mass_required(self) -> bool:
        return True

    @override
    def _compute_plan(self, problem: LinearTransportProblem) -> Float64Array:
        return ot.sinkhorn(
            problem.source_weights,
            problem.target_weights,
            problem.cost_matrix,
            reg=self.parameters.regularization,
            method=self.parameters.algorithm.value,
            numItermax=self.parameters.max_iterations,
            stopThr=self.parameters.tolerance,
        )
