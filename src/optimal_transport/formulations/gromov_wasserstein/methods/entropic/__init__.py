"""Entropy-regularized Gromov-Wasserstein transport."""

from .parameter import EntropicGromovWassersteinParameters
from .solver import EntropicGromovWassersteinSolver

__all__ = [
    "EntropicGromovWassersteinParameters",
    "EntropicGromovWassersteinSolver",
]
