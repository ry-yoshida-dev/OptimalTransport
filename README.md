# OptimalTransport

## Overview

OptimalTransport (`optimal_transport`) wraps the solvers of [POT](https://pythonot.github.io/) behind one typed API: build an immutable problem from a cost matrix or from samples, pass it to a solver driven by a validated parameter dataclass, and get back a `TransportPlan` with the coupling, its cost, and helpers such as per-point assignments and barycentric projection. Each method's parameters can also be built from a Hydra config section with a `method` and its `parameters`; the package ships a YAML preset of every method at its defaults in [config/](src/optimal_transport/config/README.md). Everything is exported from the top-level `optimal_transport` package.

| Solver | Parameters | Preset | Problem | Marginals | Regularized | POT function |
|---|---|---|---|---|---|---|
| `ExactSolver` | `ExactParameters` | `linear/exact` | `LinearTransportProblem` | Balanced | No | `ot.emd` |
| `SinkhornSolver` | `SinkhornParameters` | `linear/sinkhorn` | `LinearTransportProblem` | Balanced | Entropic | `ot.sinkhorn` |
| `UnbalancedSinkhornSolver` | `UnbalancedSinkhornParameters` | `linear/unbalanced_sinkhorn` | `LinearTransportProblem` | Relaxed (KL) | Entropic | `ot.unbalanced.sinkhorn_unbalanced` |
| `PartialSolver` | `PartialParameters` | `linear/partial` | `LinearTransportProblem` | Fixed transported mass | No | `ot.partial.partial_wasserstein` |
| `ExactGromovWassersteinSolver` | `ExactGromovWassersteinParameters` | `gromov_wasserstein/exact` | `GromovWassersteinProblem` | Balanced | No | `ot.gromov.gromov_wasserstein` |
| `EntropicGromovWassersteinSolver` | `EntropicGromovWassersteinParameters` | `gromov_wasserstein/entropic` | `GromovWassersteinProblem` | Balanced | Entropic | `ot.gromov.entropic_gromov_wasserstein` |

## Installation

```bash
pip install git+https://github.com/ry-yoshida-dev/OptimalTransport.git
```

## Usage

```python
import numpy as np

from optimal_transport import ExactSolver, LinearTransportProblem

rng = np.random.default_rng(0)
source = rng.standard_normal((40, 2))
target = rng.standard_normal((50, 2)) + 3.0

problem = LinearTransportProblem.from_samples(source, target)
plan = ExactSolver().solve(problem)
print(plan.cost)  # squared 2-Wasserstein distance
mapped = plan.barycentric_projection(target)
```

Compare point sets that live in different spaces with Gromov-Wasserstein:

```python
from optimal_transport import ExactGromovWassersteinSolver, GromovWassersteinProblem

problem = GromovWassersteinProblem.from_samples(source, rng.standard_normal((30, 3)))
plan = ExactGromovWassersteinSolver().solve(problem)
```

Build a solver from a config section, such as a copy of a preset:

```python
from dictconfig_handler import DictConfigHandler
from omegaconf import OmegaConf

from optimal_transport import LinearTransportMethodConfig

cfg = OmegaConf.create(
    {"transport": {"method": "Sinkhorn", "parameters": {"regularization": 0.5}}}
)
config = DictConfigHandler(cfg).build_dataclass(
    LinearTransportMethodConfig, "transport"
)
plan = config.build_solver().solve(problem)
```

## Components

| Component | Description |
| --- | --- |
| [src/optimal_transport/](src/optimal_transport/README.md) | The package. |
| [stubs/](stubs/ot/README.md) | Type stubs for the parts of POT the package calls. |
| [tests/](tests/README.md) | Unit tests. |
