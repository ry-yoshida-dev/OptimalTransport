"""LinearTransportParameters, the base class of linear transport method parameters."""

from __future__ import annotations

from abc import ABC
from typing import ClassVar

from ...method import TransportMethod


class LinearTransportParameters(ABC):
    """
    Base class for the parameters of a linear transport method.

    Each concrete subclass names its method in the class statement, such as
    ``class ExactParameters(LinearTransportParameters, method=TransportMethod.EXACT)``,
    which registers it so that the method's parameter type can be looked up.

    Attributes
    ----------
    method : TransportMethod
        The method these parameters configure.
    """

    method: ClassVar[TransportMethod]
    _types: ClassVar[dict[TransportMethod, type[LinearTransportParameters]]] = {}

    def __init_subclass__(cls, *, method: TransportMethod) -> None:
        """Register the subclass as the parameters of its method."""
        super().__init_subclass__()
        if method in LinearTransportParameters._types:
            raise TypeError(f"{method.value} already has linear transport parameters")
        cls.method = method
        LinearTransportParameters._types[method] = cls

    @staticmethod
    def type_of(method: TransportMethod) -> type[LinearTransportParameters]:
        """
        Get the parameter type of a linear transport method.

        Parameters
        ----------
        method : TransportMethod
            The method.

        Returns
        -------
        type[LinearTransportParameters]
            The registered parameter type.

        Raises
        ------
        ValueError
            If the method does not solve linear transport problems.
        """
        if method not in LinearTransportParameters._types:
            raise ValueError(f"{method.value} is not a linear transport method")
        return LinearTransportParameters._types[method]
