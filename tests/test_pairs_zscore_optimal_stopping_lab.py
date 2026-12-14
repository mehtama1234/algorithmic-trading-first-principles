"""Unit tests for Pairs-Trading Z-Score Optimal Stopping Lab."""

from __future__ import annotations

import unittest

from labs.pairs_zscore_optimal_stopping_lab import (
    evaluate_zscore_threshold,
    export_pairs_zscore_optimal_stopping_manifest,
)


class TestPairsZscoreOptimalStoppingLab(unittest.TestCase):
    def test_manifest_gates_and_interior_optimum(self) -> None:
        m = export_pairs_zscore_optimal_stopping_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"])
        self.assertLess(m["gate_summary"]["max_edge_conservation_error"], 1e-9)
        self.assertTrue(m["gate_summary"]["interior_optimum_verified"])
        self.assertTrue(m["gate_summary"]["tight_threshold_negative_net_sharpe"])

    def test_invalid_z_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_zscore_threshold(z_entry=0.0, spread_vol_bps=40.0, roundtrip_cost_bps=10.0)


if __name__ == "__main__":
    unittest.main()
