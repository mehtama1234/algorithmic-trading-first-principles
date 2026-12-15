"""Unit tests for Almgren-Chriss Optimal Execution Trajectory & Frontier Lab."""

from __future__ import annotations

import unittest

from labs.almgren_chriss_execution_lab import export_almgren_chriss_manifest


class TestAlmgrenChrissExecutionLab(unittest.TestCase):
    def test_pareto_frontier_monotonicity_and_share_conservation(self) -> None:
        m = export_almgren_chriss_manifest()
        gs = m["gate_summary"]
        self.assertTrue(gs["shares_conserved"])
        self.assertTrue(gs["expected_cost_monotone_increasing"])
        self.assertTrue(gs["variance_monotone_decreasing"])
        self.assertTrue(gs["front_loading_monotone_increasing"])
        self.assertTrue(gs["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
