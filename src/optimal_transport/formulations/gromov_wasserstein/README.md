# gromov_wasserstein

## Overview

Gromov-Wasserstein transport, which matches two point sets by comparing the costs within each set, so the sets may live in different feature spaces. Solvers return a `TransportPlan` whose `cost` is the Gromov-Wasserstein discrepancy.

## Components

| Component | Description |
|-----------|-------------|
| [problem.py](./problem.py) | `GromovWassersteinProblem`, built from intra-set cost matrices or from samples. |
| [solver.py](./solver.py) | Abstract base class for Gromov-Wasserstein solvers. |
| [parameter.py](./parameter.py) | `GromovWassersteinParameters`, the base class of method parameters, which registers each by its `TransportMethod`. |
| [method_config.py](./method_config.py) | `GromovWassersteinMethodConfig`, a method and its parameters as written in a config section, which builds the solver. |
| [methods/](./methods/README.md) | One folder per method with its parameters and solver. |
| [loss.py](./loss.py) | `GromovWassersteinLoss` enum comparing source and target cost entries. |

## Examples

```python
from optimal_transport import (
    EntropicGromovWassersteinParameters,
    EntropicGromovWassersteinSolver,
    GromovWassersteinProblem,
)

problem = GromovWassersteinProblem.from_samples(source_points, target_points)
parameters = EntropicGromovWassersteinParameters(regularization=0.1)
plan = EntropicGromovWassersteinSolver(parameters).solve(problem)
```
