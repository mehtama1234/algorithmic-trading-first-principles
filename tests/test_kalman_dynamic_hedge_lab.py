"""Unit tests for Kalman-Filter Dynamic Hedge-Ratio & State-Space Beta-Tracking Lab."""

from __future__ import annotations

import unittest

from labs.kalman_dynamic_hedge_lab import (
    export_kalman_dynamic_hedge_manifest,
    run_kalman_dynamic_hedge,
)


class TestKalmanDynamicHedgeLab(unittest.TestCase):
    def test_joseph_form_psd_symmetry(self) -> None:
        xs = [0.01 * ((i % 7) - 3) for i in range(40)]
        ys = [1.2 * x + 0.001 for x in xs]
        res = run_kalman_dynamic_hedge(xs, ys)
        self.assertTrue(res["psd_symmetry_conserved"])
        self.assertLess(res["max_covariance_symmetry_error"], 1e-12)

    def test_manifest_beats_static_ols_on_regime_shift(self) -> None:
        m = export_kalman_dynamic_hedge_manifest(seed=116)
        gs = m["gate_summary"]
        self.assertTrue(gs["psd_symmetry_conserved"])
        self.assertTrue(gs["kalman_beats_static_ols"])
        self.assertTrue(gs["regime_shift_tracked"])
        self.assertTrue(gs["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
