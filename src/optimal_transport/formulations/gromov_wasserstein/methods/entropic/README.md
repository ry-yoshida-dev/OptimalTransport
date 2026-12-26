# entropic

## Overview

Entropy-regularized Gromov-Wasserstein transport solved by POT's projected gradient descent (`ot.gromov.entropic_gromov_wasserstein`).

## Components

| Component | Description |
|-----------|-------------|
| [parameter.py](./parameter.py) | `EntropicGromovWassersteinParameters`, the validated settings. |
| [solver.py](./solver.py) | `EntropicGromovWassersteinSolver`, driven by `EntropicGromovWassersteinParameters`. |
