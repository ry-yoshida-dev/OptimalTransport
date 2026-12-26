"""UnbalancedSinkhornSolver, entropy-regularized transport with relaxed marginals."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import override

import ot
from array_type import Float64Array

from .....method import TransportMethod
from ...problem import LinearTransportProblem
from ...solver import LinearTransportSolver
from .parameter import UnbalancedSinkhornParameters


@dataclass(frozen=True)
class UnbalancedSinkhornSolver(LinearTransportSolver):
    """
    Entropy-regularized transport with KL-relaxed marginals, solved by POT's ``ot.unbalanced.sinkhorn_unbalanced``.

    The marginals need not carry the same total mass; mass can be created or
    destroyed at a price set by ``marginal_relaxation``.

    Attributes
    ----------
    parameters : UnbalancedSinkhornParameters
        The parameters driving the solver.
    """

    parameters: UnbalancedSinkhornParameters

    @property
    @override
    def method(self) -> TransportMethod:
        return self.parameters.method

    @property
    @override
    def is_balanced_mass_required(self) -> bool:
        return False

    @override
    def _compute_plan(self, problem: LinearTransportProblem) -> Float64Array:
        with warnings.catch_warnings():
            # POT always warns that its reference matrix c is replaced for the
            # entropy term; this API never passes c, so the warning is noise.
            warnings.filterwarnings(
                "ignore",
                message="If reg_type = entropy",
                category=UserWarning,
            )
            return ot.unbalanced.sinkhorn_unbalanced(
                problem.source_weights,
                problem.target_weights,
                problem.cost_matrix,
                reg=self.parameters.regularization,
                reg_m=self.parameters.marginal_relaxation,
                method=self.parameters.algorithm.value,
                reg_type=self.parameters.regularization_type.value,
                numItermax=self.parameters.max_iterations,
                stopThr=self.parameters.tolerance,
            )
