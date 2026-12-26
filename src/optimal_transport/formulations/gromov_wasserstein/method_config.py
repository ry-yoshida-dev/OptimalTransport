"""GromovWassersteinMethodConfig, a Gromov-Wasserstein method and its parameters from a config section."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer

from ...method import TransportMethod
from .methods import (
    EntropicGromovWassersteinParameters,
    EntropicGromovWassersteinSolver,
    ExactGromovWassersteinParameters,
    ExactGromovWassersteinSolver,
)
from .parameter import GromovWassersteinParameters
from .solver import GromovWassersteinSolver


@dataclass(frozen=True, eq=False)
class GromovWassersteinMethodConfig:
    """
    A Gromov-Wasserstein method and its parameters, as written in a config section.

    Builds from a section such as ``{method: EntropicGromovWasserstein, parameters: {regularization: 0.1}}``
    through DataclassInitializer or DictConfigHandler. The parameters are
    validated on construction, and two configs are equal when they build equal
    parameters.

    Attributes
    ----------
    method : TransportMethod
        The method, written by value; it must solve Gromov-Wasserstein problems.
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
        if not isinstance(other, GromovWassersteinMethodConfig):
            return NotImplemented
        return self.build_parameters() == other.build_parameters()

    def build_parameters(self) -> GromovWassersteinParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        GromovWassersteinParameters
            The parameters.

        Raises
        ------
        ValueError
            If the method does not solve Gromov-Wasserstein problems.
        """
        return DataclassInitializer.build(
            GromovWassersteinParameters.type_of(self.method), self.parameters
        )

    def build_solver(self) -> GromovWassersteinSolver:
        """
        Build the solver of the method.

        Returns
        -------
        GromovWassersteinSolver
            The solver.

        Raises
        ------
        NotImplementedError
            If no solver is driven by the parameters of the method.
        """
        match self.build_parameters():
            case ExactGromovWassersteinParameters() as parameters:
                return ExactGromovWassersteinSolver(parameters)
            case EntropicGromovWassersteinParameters() as parameters:
                return EntropicGromovWassersteinSolver(parameters)
            case parameters:
                raise NotImplementedError(
                    f"no Gromov-Wasserstein solver is driven by {type(parameters).__name__}"
                )
