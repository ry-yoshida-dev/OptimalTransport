"""UnbalancedSinkhornParameters, the settings of unbalanced entropic transport."""

from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from .....method import TransportMethod
from ...parameter import LinearTransportParameters
from .algorithm import UnbalancedSinkhornAlgorithm
from .regularization import EntropicRegularization


@dataclass(frozen=True)
class UnbalancedSinkhornParameters(
    LinearTransportParameters, method=TransportMethod.UNBALANCED_SINKHORN
):
    """
    Parameters of entropy-regularized transport with KL-relaxed marginals by POT's ``ot.unbalanced.sinkhorn_unbalanced``.

    Attributes
    ----------
    regularization : float
        The entropic regularization strength.
    marginal_relaxation : float
        The weight of the KL penalty on deviating from each marginal; larger
        values enforce the marginals more strictly.
    regularization_type : EntropicRegularization
        The entropic regularization term.
    algorithm : UnbalancedSinkhornAlgorithm
        The iteration scheme.
    max_iterations : int
        The maximum number of iterations.
    tolerance : float
        The change in scaling vectors at which iterations stop.
    """

    regularization: float
    marginal_relaxation: float
    regularization_type: EntropicRegularization = EntropicRegularization.KL
    algorithm: UnbalancedSinkhornAlgorithm = UnbalancedSinkhornAlgorithm.SINKHORN
    max_iterations: int = 1000
    tolerance: float = 1e-6

    def __post_init__(self) -> None:
        """Validate the settings."""
        ParameterValidator.require_finite_numbers(
            regularization=self.regularization,
            marginal_relaxation=self.marginal_relaxation,
        )
        ParameterValidator.require_instances(
            EntropicRegularization, regularization_type=self.regularization_type
        )
        ParameterValidator.require_instances(
            UnbalancedSinkhornAlgorithm, algorithm=self.algorithm
        )
        ParameterValidator.require_integers(max_iterations=self.max_iterations)
        ParameterValidator.require_real_numbers(tolerance=self.tolerance)
        if self.regularization <= 0:
            raise ValueError("regularization must be greater than 0")
        if self.marginal_relaxation <= 0:
            raise ValueError("marginal_relaxation must be greater than 0")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be greater than 0")
        if self.tolerance < 0:
            raise ValueError("tolerance must be non-negative")
