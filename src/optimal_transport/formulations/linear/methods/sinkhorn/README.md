# sinkhorn

## Overview

Entropy-regularized optimal transport solved by POT's `ot.sinkhorn`.

## Components

| Component | Description |
|-----------|-------------|
| [parameter.py](./parameter.py) | `SinkhornParameters`, the validated settings. |
| [solver.py](./solver.py) | `SinkhornSolver`, driven by `SinkhornParameters`. |
| [algorithm.py](./algorithm.py) | `SinkhornAlgorithm` enum of iteration schemes. |
