from __future__ import annotations

import unittest

from optimal_transport import (
    EntropicGromovWassersteinParameters,
    ExactParameters,
    GromovWassersteinMethodConfig,
    LinearTransportMethodConfig,
    SinkhornAlgorithm,
    SinkhornParameters,
    SinkhornSolver,
    TransportMethod,
)


class TestLinearTransportMethodConfig(unittest.TestCase):
    def test_builds_parameters_and_solver(self) -> None:
        config = LinearTransportMethodConfig(
            TransportMethod.SINKHORN,
            {"regularization": 0.5, "algorithm": "sinkhorn_log"},
        )
        expected = SinkhornParameters(
            regularization=0.5, algorithm=SinkhornAlgorithm.LOG_DOMAIN
        )
        self.assertEqual(config.build_parameters(), expected)
        self.assertEqual(config.build_solver(), SinkhornSolver(expected))

    def test_missing_parameters_take_defaults(self) -> None:
        config = LinearTransportMethodConfig(TransportMethod.EXACT)
        self.assertEqual(config.build_parameters(), ExactParameters())
        self.assertEqual(
            config,
            LinearTransportMethodConfig(
                TransportMethod.EXACT, {"max_iterations": 100000}
            ),
        )

    def test_gromov_wasserstein_method_raises(self) -> None:
        with self.assertRaises(ValueError):
            _ = LinearTransportMethodConfig(TransportMethod.GROMOV_WASSERSTEIN)

    def test_invalid_parameters_raise_on_construction(self) -> None:
        with self.assertRaises(ValueError):
            _ = LinearTransportMethodConfig(
                TransportMethod.SINKHORN, {"regularization": -1.0}
            )


class TestGromovWassersteinMethodConfig(unittest.TestCase):
    def test_builds_parameters(self) -> None:
        config = GromovWassersteinMethodConfig(
            TransportMethod.ENTROPIC_GROMOV_WASSERSTEIN, {"regularization": 0.5}
        )
        self.assertEqual(
            config.build_parameters(),
            EntropicGromovWassersteinParameters(regularization=0.5),
        )

    def test_linear_method_raises(self) -> None:
        with self.assertRaises(ValueError):
            _ = GromovWassersteinMethodConfig(TransportMethod.EXACT)


if __name__ == "__main__":
    _ = unittest.main()
