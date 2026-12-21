"""Unit tests for Kyle (1985) Lambda Price-Impact & Informed-Order-Flow Equilibrium Lab."""

from __future__ import annotations

import unittest

from labs.kyle_lambda_price_impact_lab import compute_kyle_equilibrium, export_kyle_lambda_manifest


class TestKyleLambdaPriceImpactLab(unittest.TestCase):
    def test_kyle_manifest_gates_pass(self) -> None:
        m = export_kyle_lambda_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"], m)
        self.assertLess(m["max_product_invariant_error"], 1e-12)
        self.assertLess(m["max_info_revelation_error"], 1e-12)

    def test_doubling_noise_volume_halves_price_impact(self) -> None:
        r1 = compute_kyle_equilibrium(sigma_v=3.0, sigma_u=100.0)
        r2 = compute_kyle_equilibrium(sigma_v=3.0, sigma_u=200.0)
        self.assertAlmostEqual(r1["kyle_lambda"] / r2["kyle_lambda"], 2.0, places=12)


if __name__ == "__main__":
    unittest.main()
