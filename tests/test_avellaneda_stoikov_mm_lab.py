"""Unit tests for Avellaneda-Stoikov Market-Making Inventory Skew Lab."""

from __future__ import annotations

import unittest

from labs.avellaneda_stoikov_mm_lab import (
    compute_avellaneda_stoikov_quotes,
    export_avellaneda_stoikov_mm_manifest,
)


class TestAvellanedaStoikovMmLab(unittest.TestCase):
    def test_manifest_gates_and_skew_monotonicity(self) -> None:
        m = export_avellaneda_stoikov_mm_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"])
        self.assertLess(m["gate_summary"]["max_quote_midpoint_error"], 1e-9)
        self.assertTrue(m["gate_summary"]["inventory_skew_monotonic"])
        self.assertTrue(m["gate_summary"]["vol_widens_spread"])

    def test_zero_inventory_centers_on_mid(self) -> None:
        q = compute_avellaneda_stoikov_quotes(
            mid_price=50.0,
            inventory_q=0.0,
            risk_aversion_gamma=0.1,
            volatility_sigma=1.5,
            order_intensity_kappa=2.0,
            time_remaining=0.5,
        )
        self.assertAlmostEqual(q["reservation_price"], 50.0, places=6)
        self.assertLess(q["bid_price"], 50.0)
        self.assertGreater(q["ask_price"], 50.0)


if __name__ == "__main__":
    unittest.main()
