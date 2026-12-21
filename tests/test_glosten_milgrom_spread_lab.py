"""Unit tests for Glosten-Milgrom Adverse-Selection Bid-Ask Spread Lab."""

from __future__ import annotations

import unittest

from labs.glosten_milgrom_spread_lab import (
    compute_glosten_milgrom_quotes,
    export_glosten_milgrom_manifest,
)


class TestGlostenMilgromSpreadLab(unittest.TestCase):
    def test_glosten_milgrom_manifest_gates_pass(self) -> None:
        m = export_glosten_milgrom_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"], m)
        self.assertLess(m["max_martingale_conservation_error"], 1e-12)
        self.assertLess(m["zero_alpha_spread_error"], 1e-12)

    def test_asymmetric_prior_still_conserves_martingale(self) -> None:
        q = compute_glosten_milgrom_quotes(v_low=90.0, v_high=120.0, prior_high=0.30, informed_fraction=0.40)
        self.assertLess(q["martingale_conservation_error"], 1e-12)
        self.assertGreater(q["ask"], q["prior_mean"])
        self.assertLess(q["bid"], q["prior_mean"])


if __name__ == "__main__":
    unittest.main()
