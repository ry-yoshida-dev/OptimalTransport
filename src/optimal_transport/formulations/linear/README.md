# linear

## Overview

Optimal transport whose objective is linear in the plan: the cost of moving mass from a source point to a target point is given by a cost matrix. Solvers return a `TransportPlan` whose `cost` is the linear cost without regularization terms.

## Components

| Component | Description |
|-----------|-------------|
| [problem.py](./problem.py) | `LinearTransportProblem`, built from a cost matrix or from samples. |
| [solver.py](./solver.py) | Abstract base class for linear transport solvers. |
| [parameter.py](./parameter.py) | `LinearTransportParameters`, the base class of method parameters, which registers each by its `TransportMethod`. |
| [method_config.py](./method_config.py) | `LinearTransportMethodConfig`, a method and its parameters as written in a config section, which builds the solver. |
| [methods/](./methods/README.md) | One folder per method with its parameters and solver. |

## Examples

```python
from optimal_transport import LinearTransportProblem, SinkhornParameters, SinkhornSolver

problem = LinearTransportProblem(cost_matrix, source_weights, target_weights)
plan = SinkhornSolver(SinkhornParameters(regularization=0.1)).solve(problem)
```
