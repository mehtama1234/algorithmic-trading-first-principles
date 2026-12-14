"""Unit tests for GARCH(1,1) Volatility-Clustering Persistence Lab."""

from __future__ import annotations

import unittest

from labs.garch_volatility_clustering_lab import (
    export_garch_volatility_clustering_manifest,
    forecast_garch11_variance,
)


class TestGarchVolatilityClusteringLab(unittest.TestCase):
    def test_manifest_gates_and_shock_decay(self) -> None:
        m = export_garch_volatility_clustering_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"])
        self.assertLess(m["gate_summary"]["unconditional_identity_error"], 1e-9)
        self.assertLess(m["gate_summary"]["max_forecast_conservation_error"], 1e-9)

    def test_nonstationary_persistence_raises(self) -> None:
        with self.assertRaises(ValueError):
            forecast_garch11_variance(omega=1e-6, alpha=0.15, beta=0.90, initial_var=0.0004)


if __name__ == "__main__":
    unittest.main()
