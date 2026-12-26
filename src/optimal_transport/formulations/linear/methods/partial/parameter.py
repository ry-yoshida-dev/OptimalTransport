"""PartialParameters, the settings of partial optimal transport."""

from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from .....method import TransportMethod
from ...parameter import LinearTransportParameters


@dataclass(frozen=True)
class PartialParameters(LinearTransportParameters, method=TransportMethod.PARTIAL):
    """
    Parameters of exact transport of a fixed amount of mass by POT's ``ot.partial.partial_wasserstein``.

    Attributes
    ----------
    mass : float | None
        The total mass to transport, or None to transport the smaller of the
        two total masses.
    """

    mass: float | None = None

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.mass is None:
            return
        ParameterValidator.require_finite_numbers(mass=self.mass)
        if self.mass <= 0:
            raise ValueError("mass must be greater than 0")
