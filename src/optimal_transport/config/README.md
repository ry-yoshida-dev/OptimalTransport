# config

## Overview

YAML presets holding every parameter at its default, one folder per formulation in [formulations/](../formulations/README.md), named after the method folder under its `methods/`. Each preset names the method and its parameters and builds `LinearTransportMethodConfig` or `GromovWassersteinMethodConfig`. `regularization` and `marginal_relaxation` have no default, since they depend on the scale of the costs, so their presets hold an example value. Copy a preset into an application config to change it.

## Components

| Component | Presets |
|-----------|---------|
| [linear/](./linear) | One per linear transport method |
| [gromov_wasserstein/](./gromov_wasserstein) | One per Gromov-Wasserstein method |

## Examples

```yaml
transport:
  method: Sinkhorn
  parameters:
    regularization: 0.05
    algorithm: sinkhorn_log
```

```python
config = DictConfigHandler(cfg).build_dataclass(
    LinearTransportMethodConfig, "transport"
)
plan = config.build_solver().solve(problem)
```
