# methods

## Overview

One folder per method, holding its parameter dataclass and the concrete `GromovWassersteinSolver` it drives. [config/](../../../config/README.md) holds a YAML preset of each.

## Components

| Component | Description |
|-----------|-------------|
| [exact/](./exact/README.md) | Gromov-Wasserstein transport by conditional gradient. |
| [entropic/](./entropic/README.md) | Entropy-regularized Gromov-Wasserstein transport by projected gradient descent. |
