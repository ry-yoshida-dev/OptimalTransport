# optimal_transport

## Overview

Unified optimal transport interface. Each folder of [formulations/](./formulations/README.md) holds one problem formulation with its solvers; [config/](./config/README.md) mirrors it with YAML presets, and the files here are shared by all formulations.

## Components

| Component | Description |
|-----------|-------------|
| [formulations/](./formulations/README.md) | Problem formulations and their solvers. |
| [config/](./config/README.md) | YAML presets of every solver method at its defaults. |
| [plan.py](./plan.py) | `TransportPlan`, the result type every solver returns. |
| [method.py](./method.py) | `TransportMethod` enum of the methods that produce a plan. |
| [cost_metric.py](./cost_metric.py) | `CostMetric` enum of ground metrics for building cost matrices from samples. |
| [array_validation.py](./array_validation.py) | Validation of input arrays and marginal weights. |
