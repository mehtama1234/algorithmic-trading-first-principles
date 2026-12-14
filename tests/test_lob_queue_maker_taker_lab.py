"""Unit tests for LOB Queue-Position, Adverse-Selection & Maker-vs-Taker Lab."""

from __future__ import annotations

import unittest

from labs.lob_queue_maker_taker_lab import (
    evaluate_maker_vs_taker,
    export_lob_queue_maker_taker_manifest,
)


class TestLobQueueMakerTakerLab(unittest.TestCase):
    def test_manifest_gates_and_regime_flip(self) -> None:
        m = export_lob_queue_maker_taker_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"])
        self.assertLess(m["gate_summary"]["max_conservation_error"], 1e-9)
        self.assertEqual(m["calm_front_of_queue"]["optimal_route"], "PASSIVE_MAKER")
        self.assertEqual(m["toxic_informed_flow"]["optimal_route"], "AGGRESSIVE_TAKER")

    def test_zero_queue_has_certain_fill(self) -> None:
        res = evaluate_maker_vs_taker(
            half_spread_bps=3.0,
            maker_rebate_bps=0.20,
            taker_fee_bps=0.30,
            adverse_selection_bps=0.50,
            queue_ahead_shares=0.0,
            flow_shares_per_min=1_000.0,
        )
        self.assertEqual(res["fill_probability"], 1.0)
        self.assertAlmostEqual(res["maker_expected_bps"], 2.70, places=6)


if __name__ == "__main__":
    unittest.main()
