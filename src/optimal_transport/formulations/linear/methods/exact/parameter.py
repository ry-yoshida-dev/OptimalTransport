"""ExactParameters, the settings of exact optimal transport."""

from __future__ import annotations

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from .....method import TransportMethod
from ...parameter import LinearTransportParameters


@dataclass(frozen=True)
class ExactParameters(LinearTransportParameters, method=TransportMethod.EXACT):
    """
    Parameters of exact optimal transport by POT's network simplex (``ot.emd``).

    Attributes
    ----------
    max_iterations : int
        The maximum number of simplex iterations.
    n_threads : int
        The number of OpenMP threads.
    """

    max_iterations: int = 100000
    n_threads: int = 1

    def __post_init__(self) -> None:
        """Validate the settings."""
        ParameterValidator.require_integers(
            max_iterations=self.max_iterations, n_threads=self.n_threads
        )
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be greater than 0")
        if self.n_threads <= 0:
            raise ValueError("n_threads must be greater than 0")
