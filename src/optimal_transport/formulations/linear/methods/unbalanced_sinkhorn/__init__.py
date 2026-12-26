"""Entropy-regularized transport with relaxed marginals."""

from .algorithm import UnbalancedSinkhornAlgorithm
from .parameter import UnbalancedSinkhornParameters
from .regularization import EntropicRegularization
from .solver import UnbalancedSinkhornSolver

__all__ = [
    "UnbalancedSinkhornAlgorithm",
    "UnbalancedSinkhornParameters",
    "EntropicRegularization",
    "UnbalancedSinkhornSolver",
]
