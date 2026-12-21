"""Unit tests for Constant-Product AMM Impermanent-Loss & Reciprocal-Symmetry Lab."""

from __future__ import annotations

import unittest

from labs.amm_impermanent_loss_lab import (
    compute_amm_impermanent_loss,
    export_amm_impermanent_loss_manifest,
)


class TestAmmImpermanentLossLab(unittest.TestCase):
    def test_amm_manifest_gates_pass(self) -> None:
        m = export_amm_impermanent_loss_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"], m)
        self.assertLess(m["max_conservation_error"], 1e-12)

    def test_reciprocal_symmetry_at_4x_and_quarter(self) -> None:
        r_up = compute_amm_impermanent_loss(price_ratio=4.0)
        r_dn = compute_amm_impermanent_loss(price_ratio=0.25)
        self.assertAlmostEqual(r_up["impermanent_loss"], r_dn["impermanent_loss"], places=12)
        self.assertAlmostEqual(r_up["impermanent_loss"], -0.20, places=12)


if __name__ == "__main__":
    unittest.main()
