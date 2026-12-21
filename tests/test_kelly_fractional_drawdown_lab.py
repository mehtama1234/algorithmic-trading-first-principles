"""Unit tests for Kelly Criterion & Fractional-Kelly Drawdown Frontier Lab."""

from __future__ import annotations

import unittest

from labs.kelly_fractional_drawdown_lab import compute_kelly_frontier, export_kelly_manifest


class TestKellyFractionalDrawdownLab(unittest.TestCase):
    def test_kelly_manifest_gates_pass(self) -> None:
        m = export_kelly_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"], m)
        self.assertLess(m["max_quadratic_conservation_error"], 1e-12)
        self.assertAlmostEqual(m["half_kelly_growth_ratio"], 0.75, places=5)

    def test_kelly_scales_inversely_with_variance(self) -> None:
        r1 = compute_kelly_frontier(mu=0.10, rf=0.04, sigma=0.20)
        r2 = compute_kelly_frontier(mu=0.10, rf=0.04, sigma=0.40)
        self.assertAlmostEqual(r1["f_star"] / r2["f_star"], 4.0, places=9)


if __name__ == "__main__":
    unittest.main()
