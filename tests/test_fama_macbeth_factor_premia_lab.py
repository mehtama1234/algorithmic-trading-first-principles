"""Unit tests for Fama-MacBeth Two-Pass Factor Risk-Premium Lab."""

from __future__ import annotations

import unittest

from labs.fama_macbeth_factor_premia_lab import (
    export_fama_macbeth_manifest,
    run_cross_sectional_ols,
)


class TestFamaMacBethFactorPremiaLab(unittest.TestCase):
    def test_cross_sectional_ols_exact_orthogonality(self) -> None:
        betas = [[0.8, -0.5], [1.0, 0.2], [1.2, 0.9], [0.7, -0.8], [1.4, 0.4], [0.9, 0.1]]
        returns = [0.01, 0.018, 0.025, 0.005, 0.028, 0.014]
        res = run_cross_sectional_ols(betas, returns)
        self.assertLess(res["max_orthogonality_error"], 1e-12)

    def test_manifest_recovers_true_premia_and_rejects_noise(self) -> None:
        manifest = export_fama_macbeth_manifest(seed=112)
        gs = manifest["gate_summary"]
        self.assertTrue(gs["orthogonality_conserved"])
        self.assertTrue(gs["true_factors_significant"])
        self.assertTrue(gs["noise_factor_rejected"])
        self.assertTrue(gs["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
