"""Unit tests for Ledoit-Wolf Linear Shrinkage Covariance Lab."""

from __future__ import annotations

import unittest

from labs.ledoit_wolf_shrinkage_lab import export_ledoit_wolf_manifest


class TestLedoitWolfShrinkageLab(unittest.TestCase):
    def test_ledoit_wolf_trace_conservation_and_oos_dominance(self) -> None:
        m = export_ledoit_wolf_manifest(seed=140)
        gs = m["gate_summary"]
        self.assertTrue(gs["trace_conserved"])
        self.assertTrue(gs["frobenius_error_reduced"])
        self.assertTrue(gs["oos_gmv_vol_reduced"])
        self.assertTrue(gs["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
