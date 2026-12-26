# unbalanced_sinkhorn

## Overview

Entropy-regularized transport with KL-relaxed marginals, solved by POT's `ot.unbalanced.sinkhorn_unbalanced`.

## Components

| Component | Description |
|-----------|-------------|
| [parameter.py](./parameter.py) | `UnbalancedSinkhornParameters`, the validated settings. |
| [solver.py](./solver.py) | `UnbalancedSinkhornSolver`, driven by `UnbalancedSinkhornParameters`. |
| [algorithm.py](./algorithm.py) | `UnbalancedSinkhornAlgorithm` enum of iteration schemes. |
| [regularization.py](./regularization.py) | `EntropicRegularization` enum of entropic regularization terms. |
