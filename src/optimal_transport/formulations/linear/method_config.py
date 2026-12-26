"""LinearTransportMethodConfig, a linear transport method and its parameters from a config section."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer

from ...method import TransportMethod
from .methods import (
    ExactParameters,
    ExactSolver,
    PartialParameters,
    PartialSolver,
    SinkhornParameters,
    SinkhornSolver,
    UnbalancedSinkhornParameters,
    UnbalancedSinkhornSolver,
)
from .parameter import LinearTransportParameters
from .solver import LinearTransportSolver


@dataclass(frozen=True, eq=False)
class LinearTransportMethodConfig:
    """
    A linear transport method and its parameters, as written in a config section.

    Builds from a section such as ``{method: Sinkhorn, parameters: {regularization: 0.1}}``
    through DataclassInitializer or DictConfigHandler. The parameters are
    validated on construction, and two configs are equal when they build equal
    parameters.

    Attributes
    ----------
    method : TransportMethod
        The method, written by value; it must solve linear transport problems.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass; missing fields take their
        defaults.
    """

    method: TransportMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the parameters by building them."""
        _ = self.build_parameters()

    @override
    def __eq__(self, other: object) -> bool:
        """Compare the parameters the two configs build."""
        if not isinstance(other, LinearTransportMethodConfig):
            return NotImplemented
        return self.build_parameters() == other.build_parameters()

    def build_parameters(self) -> LinearTransportParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        LinearTransportParameters
            The parameters.

        Raises
        ------
        ValueError
            If the method does not solve linear transport problems.
        """
        return DataclassInitializer.build(
            LinearTransportParameters.type_of(self.method), self.parameters
        )

    def build_solver(self) -> LinearTransportSolver:
        """
        Build the solver of the method.

        Returns
        -------
        LinearTransportSolver
            The solver.

        Raises
        ------
        NotImplementedError
            If no solver is driven by the parameters of the method.
        """
        match self.build_parameters():
            case ExactParameters() as parameters:
                return ExactSolver(parameters)
            case SinkhornParameters() as parameters:
                return SinkhornSolver(parameters)
            case UnbalancedSinkhornParameters() as parameters:
                return UnbalancedSinkhornSolver(parameters)
            case PartialParameters() as parameters:
                return PartialSolver(parameters)
            case parameters:
                raise NotImplementedError(
                    f"no linear transport solver is driven by {type(parameters).__name__}"
                )
