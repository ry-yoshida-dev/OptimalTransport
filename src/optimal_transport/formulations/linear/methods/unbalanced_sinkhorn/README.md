# unbalanced_sinkhorn

## Overview

Entropy-regularized transport with KL-relaxed marginals, solved by POT's `ot.unbalanced.sinkhorn_unbalanced`.

## Components

| Component | Description |
|-----------|-------------|
| [solver.py](./solver.py) | `UnbalancedSinkhornSolver`. |
| [algorithm.py](./algorithm.py) | `UnbalancedSinkhornAlgorithm` enum of iteration schemes. |
| [regularization.py](./regularization.py) | `EntropicRegularization` enum of entropic regularization terms. |
