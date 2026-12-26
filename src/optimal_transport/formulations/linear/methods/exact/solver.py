"""ExactSolver, exact optimal transport by network simplex."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import ot
from array_type import Float64Array

from .....method import TransportMethod
from ...problem import LinearTransportProblem
from ...solver import LinearTransportSolver
from .parameter import ExactParameters


@dataclass(frozen=True)
class ExactSolver(LinearTransportSolver):
    """
    Exact optimal transport solved by POT's network simplex (``ot.emd``).

    Attributes
    ----------
    parameters : ExactParameters
        The parameters driving the solver.
    """

    parameters: ExactParameters = field(default_factory=ExactParameters)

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
        return ot.emd(
            problem.source_weights,
            problem.target_weights,
            problem.cost_matrix,
            numItermax=self.parameters.max_iterations,
            numThreads=self.parameters.n_threads,
            check_marginals=False,
        )
