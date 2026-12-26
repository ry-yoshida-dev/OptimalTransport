"""GromovWassersteinParameters, the base class of Gromov-Wasserstein method parameters."""

from __future__ import annotations

from abc import ABC
from typing import ClassVar

from ...method import TransportMethod


class GromovWassersteinParameters(ABC):
    """
    Base class for the parameters of a Gromov-Wasserstein method.

    Each concrete subclass names its method in the class statement, such as
    ``class ExactGromovWassersteinParameters(GromovWassersteinParameters, method=TransportMethod.GROMOV_WASSERSTEIN)``,
    which registers it so that the method's parameter type can be looked up.

    Attributes
    ----------
    method : TransportMethod
        The method these parameters configure.
    """

    method: ClassVar[TransportMethod]
    _types: ClassVar[dict[TransportMethod, type[GromovWassersteinParameters]]] = {}

    def __init_subclass__(cls, *, method: TransportMethod) -> None:
        """Register the subclass as the parameters of its method."""
        super().__init_subclass__()
        if method in GromovWassersteinParameters._types:
            raise TypeError(f"{method.value} already has Gromov-Wasserstein parameters")
        cls.method = method
        GromovWassersteinParameters._types[method] = cls

    @staticmethod
    def type_of(method: TransportMethod) -> type[GromovWassersteinParameters]:
        """
        Get the parameter type of a Gromov-Wasserstein method.

        Parameters
        ----------
        method : TransportMethod
            The method.

        Returns
        -------
        type[GromovWassersteinParameters]
            The registered parameter type.

        Raises
        ------
        ValueError
            If the method does not solve Gromov-Wasserstein problems.
        """
        if method not in GromovWassersteinParameters._types:
            raise ValueError(f"{method.value} is not a Gromov-Wasserstein method")
        return GromovWassersteinParameters._types[method]
