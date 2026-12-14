"""Unit tests for Ornstein-Uhlenbeck Half-Life & Mean-Reversion Lab."""

from __future__ import annotations

import unittest

from labs.ou_mean_reversion_half_life_lab import (
    export_ou_mean_reversion_manifest,
    fit_ou_half_life,
)


class TestOuMeanReversionHalfLifeLab(unittest.TestCase):
    def test_manifest_gates_and_decoy_rejection(self) -> None:
        m = export_ou_mean_reversion_manifest(seed=2026)
        self.assertTrue(m["gate_summary"]["all_gates_passed"])
        self.assertLess(m["gate_summary"]["half_life_identity_error"], 1e-9)
        self.assertTrue(m["gate_summary"]["decoy_rejected"])

    def test_short_series_raises(self) -> None:
        with self.assertRaises(ValueError):
            fit_ou_half_life([1.0, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
