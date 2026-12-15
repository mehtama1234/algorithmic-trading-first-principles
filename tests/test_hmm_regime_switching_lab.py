"""Unit tests for HMM 2-State Regime-Switching Forward-Backward Lab."""

from __future__ import annotations

import unittest

from labs.hmm_regime_switching_lab import export_hmm_regime_switching_manifest


class TestHmmRegimeSwitchingLab(unittest.TestCase):
    def test_hmm_simplex_conservation_and_crisis_detection(self) -> None:
        m = export_hmm_regime_switching_manifest(seed=128)
        gs = m["gate_summary"]
        self.assertTrue(gs["simplex_conserved"])
        self.assertTrue(gs["regime_accuracy_above_85pct"])
        self.assertTrue(gs["crisis_drawdown_reduced"])
        self.assertTrue(gs["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
