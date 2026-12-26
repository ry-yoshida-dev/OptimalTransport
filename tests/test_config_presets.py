from __future__ import annotations

import unittest
from importlib.resources import files
from importlib.resources.abc import Traversable

from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from optimal_transport import (
    EntropicGromovWassersteinParameters,
    ExactGromovWassersteinParameters,
    ExactParameters,
    GromovWassersteinMethodConfig,
    GromovWassersteinParameters,
    LinearTransportMethodConfig,
    LinearTransportParameters,
    PartialParameters,
    SinkhornParameters,
    TransportMethod,
    UnbalancedSinkhornParameters,
)

_CONFIG: Traversable = files("optimal_transport") / "config"

_LINEAR_DEFAULTS: dict[str, LinearTransportParameters] = {
    "exact": ExactParameters(),
    "sinkhorn": SinkhornParameters(regularization=0.1),
    "unbalanced_sinkhorn": UnbalancedSinkhornParameters(
        regularization=0.1, marginal_relaxation=1.0
    ),
    "partial": PartialParameters(),
}
_GROMOV_WASSERSTEIN_DEFAULTS: dict[str, GromovWassersteinParameters] = {
    "exact": ExactGromovWassersteinParameters(),
    "entropic": EntropicGromovWassersteinParameters(regularization=0.1),
}


def _handler(preset: Traversable) -> DictConfigHandler:
    cfg = OmegaConf.create({"transport": OmegaConf.create(preset.read_text())})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg)


def _preset_names(formulation: str) -> set[str]:
    return {
        entry.name.removesuffix(".yaml")
        for entry in (_CONFIG / formulation).iterdir()
        if entry.name.endswith(".yaml")
    }


class TestLinearPresets(unittest.TestCase):
    def test_every_preset_builds_its_defaults(self) -> None:
        self.assertEqual(_preset_names("linear"), set(_LINEAR_DEFAULTS))
        for name, defaults in _LINEAR_DEFAULTS.items():
            with self.subTest(preset=name):
                config = _handler(_CONFIG / "linear" / f"{name}.yaml").build_dataclass(
                    LinearTransportMethodConfig, "transport"
                )
                self.assertEqual(config.build_parameters(), defaults)
                self.assertEqual(config.build_solver().method, defaults.method)

    def test_every_linear_method_has_a_preset(self) -> None:
        self.assertEqual(
            {defaults.method for defaults in _LINEAR_DEFAULTS.values()},
            {
                TransportMethod.EXACT,
                TransportMethod.SINKHORN,
                TransportMethod.UNBALANCED_SINKHORN,
                TransportMethod.PARTIAL,
            },
        )


class TestGromovWassersteinPresets(unittest.TestCase):
    def test_every_preset_builds_its_defaults(self) -> None:
        self.assertEqual(
            _preset_names("gromov_wasserstein"), set(_GROMOV_WASSERSTEIN_DEFAULTS)
        )
        for name, defaults in _GROMOV_WASSERSTEIN_DEFAULTS.items():
            with self.subTest(preset=name):
                config = _handler(
                    _CONFIG / "gromov_wasserstein" / f"{name}.yaml"
                ).build_dataclass(GromovWassersteinMethodConfig, "transport")
                self.assertEqual(config.build_parameters(), defaults)
                self.assertEqual(config.build_solver().method, defaults.method)


if __name__ == "__main__":
    _ = unittest.main()
