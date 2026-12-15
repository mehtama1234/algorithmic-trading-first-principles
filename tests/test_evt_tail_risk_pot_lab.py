"""Unit tests for EVT Peaks-Over-Threshold Generalized Pareto Tail-Risk Lab."""

from __future__ import annotations

import unittest

from labs.evt_tail_risk_pot_lab import export_evt_tail_risk_manifest


class TestEvtTailRiskPotLab(unittest.TestCase):
    def test_evt_manifest_coherence_and_fat_tail_capture(self) -> None:
        m = export_evt_tail_risk_manifest(seed=120)
        gs = m["gate_summary"]
        self.assertTrue(gs["coherence_conserved"])
        self.assertTrue(gs["heavy_tail_detected"])
        self.assertTrue(gs["evt_dominates_gaussian"])
        self.assertTrue(gs["evt_tracks_empirical_tail"])
        self.assertTrue(gs["all_gates_passed"])
        self.assertLess(m["evt_summary"]["es_var_conservation_error"], 1e-12)


if __name__ == "__main__":
    unittest.main()
