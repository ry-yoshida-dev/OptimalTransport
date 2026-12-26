"""Entropy-regularized optimal transport by Sinkhorn iterations."""

from .algorithm import SinkhornAlgorithm
from .parameter import SinkhornParameters
from .solver import SinkhornSolver

__all__ = [
    "SinkhornAlgorithm",
    "SinkhornParameters",
    "SinkhornSolver",
]
