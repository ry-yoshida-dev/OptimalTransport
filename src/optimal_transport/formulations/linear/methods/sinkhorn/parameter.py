"""SinkhornParameters, the settings of entropy-regularized optimal transport."""

from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from .....method import TransportMethod
from ...parameter import LinearTransportParameters
from .algorithm import SinkhornAlgorithm


@dataclass(frozen=True)
class SinkhornParameters(LinearTransportParameters, method=TransportMethod.SINKHORN):
    """
    Parameters of entropy-regularized optimal transport by POT's ``ot.sinkhorn``.

    Attributes
    ----------
    regularization : float
        The entropic regularization strength; larger values give smoother plans
        and faster convergence. Choose it relative to the scale of the costs.
    algorithm : SinkhornAlgorithm
        The iteration scheme.
    max_iterations : int
        The maximum number of iterations.
    tolerance : float
        The marginal violation at which iterations stop.
    """

    regularization: float
    algorithm: SinkhornAlgorithm = SinkhornAlgorithm.SINKHORN
    max_iterations: int = 1000
    tolerance: float = 1e-9

    def __post_init__(self) -> None:
        """Validate the settings."""
        ParameterValidator.require_finite_numbers(regularization=self.regularization)
        ParameterValidator.require_instances(
            SinkhornAlgorithm, algorithm=self.algorithm
        )
        ParameterValidator.require_integers(max_iterations=self.max_iterations)
        ParameterValidator.require_real_numbers(tolerance=self.tolerance)
        if self.regularization <= 0:
            raise ValueError("regularization must be greater than 0")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be greater than 0")
        if self.tolerance < 0:
            raise ValueError("tolerance must be non-negative")
