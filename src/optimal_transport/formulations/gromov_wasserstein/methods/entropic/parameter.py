"""EntropicGromovWassersteinParameters, the settings of entropic Gromov-Wasserstein transport."""

from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from .....method import TransportMethod
from ...loss import GromovWassersteinLoss
from ...parameter import GromovWassersteinParameters


@dataclass(frozen=True)
class EntropicGromovWassersteinParameters(
    GromovWassersteinParameters, method=TransportMethod.ENTROPIC_GROMOV_WASSERSTEIN
):
    """
    Parameters of entropy-regularized Gromov-Wasserstein transport by POT's projected gradient descent (``ot.gromov.entropic_gromov_wasserstein``).

    Attributes
    ----------
    regularization : float
        The entropic regularization strength; choose it relative to the scale
        of the cost matrices.
    loss : GromovWassersteinLoss
        The loss comparing source and target cost entries.
    max_iterations : int
        The maximum number of outer iterations.
    tolerance : float
        The change of the plan at which iterations stop.
    """

    regularization: float
    loss: GromovWassersteinLoss = GromovWassersteinLoss.SQUARE
    max_iterations: int = 1000
    tolerance: float = 1e-9

    def __post_init__(self) -> None:
        """Validate the settings."""
        ParameterValidator.require_finite_numbers(regularization=self.regularization)
        ParameterValidator.require_instances(GromovWassersteinLoss, loss=self.loss)
        ParameterValidator.require_integers(max_iterations=self.max_iterations)
        ParameterValidator.require_real_numbers(tolerance=self.tolerance)
        if self.regularization <= 0:
            raise ValueError("regularization must be greater than 0")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be greater than 0")
        if self.tolerance < 0:
            raise ValueError("tolerance must be non-negative")
