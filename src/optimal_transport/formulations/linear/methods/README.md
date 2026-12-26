# methods

## Overview

One folder per method, holding its parameter dataclass and the concrete `LinearTransportSolver` it drives. [config/](../../../config/README.md) holds a YAML preset of each.

## Components

| Component | Description |
|-----------|-------------|
| [exact/](./exact/README.md) | Exact transport by network simplex. |
| [sinkhorn/](./sinkhorn/README.md) | Entropy-regularized transport. |
| [unbalanced_sinkhorn/](./unbalanced_sinkhorn/README.md) | Entropy-regularized transport with relaxed marginals. |
| [partial/](./partial/README.md) | Exact transport of a fixed amount of mass. |
