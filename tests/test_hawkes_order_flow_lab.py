"""Unit tests for Hawkes Self-Exciting Order-Flow Clustering Lab."""

from __future__ import annotations

import unittest

from labs.hawkes_order_flow_lab import compute_hawkes_stationarity, export_hawkes_order_flow_manifest


class TestHawkesOrderFlowLab(unittest.TestCase):
    def test_hawkes_manifest_gates_pass(self) -> None:
        m = export_hawkes_order_flow_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"], m)
        self.assertLess(m["max_stationarity_conservation_error"], 1e-12)
        self.assertLess(m["max_endogenous_conservation_error"], 1e-12)

    def test_supercritical_raises(self) -> None:
        with self.assertRaises(ValueError):
            compute_hawkes_stationarity(baseline_mu=1.0, alpha=1.05, beta=1.0)


if __name__ == "__main__":
    unittest.main()
