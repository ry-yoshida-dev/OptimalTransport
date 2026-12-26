"""ExactGromovWassersteinSolver, Gromov-Wasserstein transport by conditional gradient."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import ot
from array_type import Float64Array

from .....method import TransportMethod
from ...problem import GromovWassersteinProblem
from ...solver import GromovWassersteinSolver
from .parameter import ExactGromovWassersteinParameters


@dataclass(frozen=True)
class ExactGromovWassersteinSolver(GromovWassersteinSolver):
    """
    Gromov-Wasserstein transport solved by POT's conditional gradient (``ot.gromov.gromov_wasserstein``).

    Attributes
    ----------
    parameters : ExactGromovWassersteinParameters
        The parameters driving the solver.
    """

    parameters: ExactGromovWassersteinParameters = field(
        default_factory=ExactGromovWassersteinParameters
    )

    @property
    @override
    def method(self) -> TransportMethod:
        return self.parameters.method

    @override
    def _compute_plan_and_cost(
        self, problem: GromovWassersteinProblem
    ) -> tuple[Float64Array, float]:
        matrix, log = ot.gromov.gromov_wasserstein(
            problem.source_cost_matrix,
            problem.target_cost_matrix,
            problem.source_weights,
            problem.target_weights,
            loss_fun=self.parameters.loss.value,
            log=True,
            max_iter=self.parameters.max_iterations,
            tol_rel=self.parameters.relative_tolerance,
            tol_abs=self.parameters.absolute_tolerance,
        )
        return matrix, float(log["gw_dist"])
