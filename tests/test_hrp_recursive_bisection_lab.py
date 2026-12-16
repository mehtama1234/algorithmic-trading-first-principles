"""Unit tests for Hierarchical Risk Parity (HRP) Recursive-Bisection Lab."""

from __future__ import annotations

import unittest

from labs.hrp_recursive_bisection_lab import compute_hrp_weights, export_hrp_manifest


class TestHrpRecursiveBisectionLab(unittest.TestCase):
    def test_hrp_manifest_gates_pass(self) -> None:
        m = export_hrp_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"], m)
        self.assertLess(m["simplex_conservation_error"], 1e-12)
        self.assertLess(m["hrp_annual_vol"], m["equal_weight_annual_vol"])

    def test_hrp_two_asset_exact_inverse_variance(self) -> None:
        cov = [[0.04, 0.0], [0.0, 0.01]]
        res = compute_hrp_weights(cov)
        self.assertAlmostEqual(res["weights"][0], 0.2, places=12)
        self.assertAlmostEqual(res["weights"][1], 0.8, places=12)


if __name__ == "__main__":
    unittest.main()
