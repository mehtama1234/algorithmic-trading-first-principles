"""Unit tests for Almgren-Chriss Optimal Execution Trajectory Lab."""

from __future__ import annotations

import unittest

from labs.almgren_chriss_execution_lab import (
    compute_almgren_chriss_trajectory,
    export_almgren_chriss_manifest,
)


class TestAlmgrenChrissExecutionLab(unittest.TestCase):
    def test_almgren_chriss_manifest_gates_pass(self) -> None:
        m = export_almgren_chriss_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"], m)
        self.assertLess(m["max_liquidation_conservation_error"], 1e-9)

    def test_twap_limit_is_uniform(self) -> None:
        res = compute_almgren_chriss_trajectory(total_shares=10_000.0, horizon_steps=5, risk_aversion=0.0)
        for s in res["slices"]:
            self.assertAlmostEqual(s, 2_000.0, places=9)


if __name__ == "__main__":
    unittest.main()
