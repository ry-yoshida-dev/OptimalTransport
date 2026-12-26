"""Gromov-Wasserstein transport by conditional gradient."""

from .parameter import ExactGromovWassersteinParameters
from .solver import ExactGromovWassersteinSolver

__all__ = [
    "ExactGromovWassersteinParameters",
    "ExactGromovWassersteinSolver",
]
