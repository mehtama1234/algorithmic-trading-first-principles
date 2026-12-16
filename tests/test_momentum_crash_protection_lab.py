"""Unit tests for Cross-Sectional Momentum Crash-Protection & Vol-Scaling Lab."""

from __future__ import annotations

import unittest

from labs.momentum_crash_protection_lab import export_momentum_crash_manifest


class TestMomentumCrashProtectionLab(unittest.TestCase):
    def test_vol_managed_momentum_beats_raw_on_crashes(self) -> None:
        m = export_momentum_crash_manifest(seed=132)
        gs = m["gate_summary"]
        self.assertTrue(gs["wealth_log_conserved"])
        self.assertTrue(gs["sharpe_improved"])
        self.assertTrue(gs["crash_drawdown_reduced"])
        self.assertTrue(gs["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
