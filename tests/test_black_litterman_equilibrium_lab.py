"""Unit tests for Black-Litterman Reverse-Optimized Equilibrium & View-Confidence Lab."""

from __future__ import annotations

import unittest

from labs.black_litterman_equilibrium_lab import export_black_litterman_manifest


class TestBlackLittermanEquilibriumLab(unittest.TestCase):
    def test_zero_view_conservation_and_confidence_monotonicity(self) -> None:
        m = export_black_litterman_manifest()
        gs = m["gate_summary"]
        self.assertTrue(gs["zero_view_identity_conserved"])
        self.assertTrue(gs["view_confidence_monotone"])
        self.assertTrue(gs["posterior_converges_to_view"])
        self.assertTrue(gs["all_gates_passed"])
        self.assertLess(m["zero_view_identity_error"], 1e-12)


if __name__ == "__main__":
    unittest.main()
