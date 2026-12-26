# formulations

## Overview

Optimal transport problem formulations, each with its problem type, solver and parameter base classes, a method config that builds a solver from a config section, and one folder per method under `methods/`.

## Components

| Component | Description |
|-----------|-------------|
| [linear/](./linear/README.md) | Transport with a source-to-target cost matrix. |
| [gromov_wasserstein/](./gromov_wasserstein/README.md) | Gromov-Wasserstein transport, which compares the internal geometry of two point sets. |
