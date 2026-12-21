"""Unit tests for Ornstein-Uhlenbeck Mean-Reversion Half-Life & Pairs-Trading Lab."""

from __future__ import annotations

import unittest

from labs.ou_mean_reversion_pairs_lab import (
    compute_ou_pairs_analytics,
    export_ou_mean_reversion_manifest,
)


class TestOuMeanReversionPairsLab(unittest.TestCase):
    def test_ou_manifest_gates_pass(self) -> None:
        m = export_ou_mean_reversion_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"], m)
        self.assertLess(m["max_conservation_error"], 1e-12)

    def test_doubling_theta_halves_half_life(self) -> None:
        r1 = compute_ou_pairs_analytics(theta=2.0)
        r2 = compute_ou_pairs_analytics(theta=4.0)
        self.assertAlmostEqual(r1["half_life_years"] / r2["half_life_years"], 2.0, places=12)


if __name__ == "__main__":
    unittest.main()
