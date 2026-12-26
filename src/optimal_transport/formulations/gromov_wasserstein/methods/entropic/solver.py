"""EntropicGromovWassersteinSolver, entropy-regularized Gromov-Wasserstein transport."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import ot
from array_type import Float64Array

from .....method import TransportMethod
from ...problem import GromovWassersteinProblem
from ...solver import GromovWassersteinSolver
from .parameter import EntropicGromovWassersteinParameters


@dataclass(frozen=True)
class EntropicGromovWassersteinSolver(GromovWassersteinSolver):
    """
    Entropy-regularized Gromov-Wasserstein transport solved by POT's projected gradient descent (``ot.gromov.entropic_gromov_wasserstein``).

    Attributes
    ----------
    parameters : EntropicGromovWassersteinParameters
        The parameters driving the solver.
    """

    parameters: EntropicGromovWassersteinParameters

    @property
    @override
    def method(self) -> TransportMethod:
        return self.parameters.method

    @override
    def _compute_plan_and_cost(
        self, problem: GromovWassersteinProblem
    ) -> tuple[Float64Array, float]:
        matrix, log = ot.gromov.entropic_gromov_wasserstein(
            problem.source_cost_matrix,
            problem.target_cost_matrix,
            problem.source_weights,
            problem.target_weights,
            loss_fun=self.parameters.loss.value,
            epsilon=self.parameters.regularization,
            max_iter=self.parameters.max_iterations,
            tol=self.parameters.tolerance,
            log=True,
        )
        return matrix, float(log["gw_dist"])
