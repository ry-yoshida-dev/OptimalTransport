"""ExactGromovWassersteinParameters, the settings of conditional-gradient Gromov-Wasserstein transport."""

from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from .....method import TransportMethod
from ...loss import GromovWassersteinLoss
from ...parameter import GromovWassersteinParameters


@dataclass(frozen=True)
class ExactGromovWassersteinParameters(
    GromovWassersteinParameters, method=TransportMethod.GROMOV_WASSERSTEIN
):
    """
    Parameters of Gromov-Wasserstein transport by POT's conditional gradient (``ot.gromov.gromov_wasserstein``).

    Attributes
    ----------
    loss : GromovWassersteinLoss
        The loss comparing source and target cost entries.
    max_iterations : int
        The maximum number of conditional gradient iterations.
    relative_tolerance : float
        The relative change of the objective at which iterations stop.
    absolute_tolerance : float
        The absolute change of the objective at which iterations stop.
    """

    loss: GromovWassersteinLoss = GromovWassersteinLoss.SQUARE
    max_iterations: int = 10000
    relative_tolerance: float = 1e-9
    absolute_tolerance: float = 1e-9

    def __post_init__(self) -> None:
        """Validate the settings."""
        ParameterValidator.require_instances(GromovWassersteinLoss, loss=self.loss)
        ParameterValidator.require_integers(max_iterations=self.max_iterations)
        ParameterValidator.require_real_numbers(
            relative_tolerance=self.relative_tolerance,
            absolute_tolerance=self.absolute_tolerance,
        )
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be greater than 0")
        if self.relative_tolerance < 0:
            raise ValueError("relative_tolerance must be non-negative")
        if self.absolute_tolerance < 0:
            raise ValueError("absolute_tolerance must be non-negative")
