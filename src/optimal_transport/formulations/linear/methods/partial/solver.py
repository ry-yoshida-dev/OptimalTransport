"""PartialSolver, exact transport of a fixed amount of mass."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import ot
from array_type import Float64Array

from .....method import TransportMethod
from ...problem import LinearTransportProblem
from ...solver import LinearTransportSolver
from .parameter import PartialParameters


@dataclass(frozen=True)
class PartialSolver(LinearTransportSolver):
    """
    Exact transport of a fixed amount of mass, solved by POT's ``ot.partial.partial_wasserstein``.

    Points that are expensive to match can be left out, which makes the plan
    robust to outliers and to points without a counterpart.

    Attributes
    ----------
    parameters : PartialParameters
        The parameters driving the solver.
    """

    parameters: PartialParameters = field(default_factory=PartialParameters)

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
        requested_mass = self.parameters.mass
        max_mass = float(
            min(problem.source_weights.sum(), problem.target_weights.sum())
        )
        if requested_mass is not None and requested_mass > max_mass:
            raise ValueError(
                f"mass: {requested_mass} exceeds the smaller total mass of the problem, {max_mass}"
            )
        # POT accepts only marginals within the simplex; scaling both by the larger
        # total keeps any mass unit and scales the plan back.
        scale = float(max(problem.source_weights.sum(), problem.target_weights.sum()))
        source_weights = problem.source_weights / scale
        target_weights = problem.target_weights / scale
        # Clip so that rounding in the scaling cannot push the mass above the
        # smaller scaled total when the mass equals the smaller total.
        mass = (
            None
            if requested_mass is None
            else min(
                requested_mass / scale,
                float(min(source_weights.sum(), target_weights.sum())),
            )
        )
        plan = ot.partial.partial_wasserstein(
            source_weights, target_weights, problem.cost_matrix, m=mass
        )
        return plan * scale
