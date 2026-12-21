"""Unit tests for Avellaneda-Stoikov Optimal Market-Making Inventory Lab."""

from __future__ import annotations

import unittest

from labs.avellaneda_stoikov_mm_lab import (
    compute_avellaneda_stoikov_quotes,
    export_avellaneda_stoikov_manifest,
)


class TestAvellanedaStoikovMmLab(unittest.TestCase):
    def test_avellaneda_stoikov_manifest_gates_pass(self) -> None:
        m = export_avellaneda_stoikov_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"], m)
        self.assertLess(m["max_quote_conservation_error"], 1e-12)
        self.assertLess(m["zero_inventory_symmetry_error"], 1e-12)

    def test_short_inventory_skews_reservation_above_mid(self) -> None:
        q = compute_avellaneda_stoikov_quotes(mid_price=100.0, inventory=-15.0)
        self.assertGreater(q["reservation_price"], 100.0)


if __name__ == "__main__":
    unittest.main()
