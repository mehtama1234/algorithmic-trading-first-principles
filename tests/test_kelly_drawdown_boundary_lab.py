"""Unit tests for Dynamic Kelly-Criterion Drawdown-Boundary Lab."""

from __future__ import annotations

import unittest

from labs.kelly_drawdown_boundary_lab import (
    evaluate_kelly_growth,
    export_kelly_drawdown_boundary_manifest,
)


class TestKellyDrawdownBoundaryLab(unittest.TestCase):
    def test_manifest_gates_and_half_kelly_identity(self) -> None:
        m = export_kelly_drawdown_boundary_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"])
        self.assertLess(m["gate_summary"]["half_kelly_identity_error"], 1e-8)
        self.assertLess(m["gate_summary"]["double_kelly_ruin_error"], 1e-8)
        self.assertTrue(m["gate_summary"]["over_kelly_underperforms_rf"])

    def test_zero_vol_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_kelly_growth(expected_return=0.10, riskfree_rate=0.04, volatility=0.0, leverage_fraction=1.0)


if __name__ == "__main__":
    unittest.main()
