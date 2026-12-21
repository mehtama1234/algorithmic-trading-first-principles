"""Unit tests for Perpetual-Futures Funding-Rate Basis & Carry-Arbitrage Lab."""

from __future__ import annotations

import unittest

from labs.perp_funding_carry_lab import (
    PerpFundingCarryConfig,
    run_perp_funding_carry_lab,
)


class TestPerpFundingCarryLab(unittest.TestCase):
    def test_default_conservation_and_delta_neutrality(self) -> None:
        res = run_perp_funding_carry_lab()
        self.assertTrue(res["conservation"]["all_conserved"], res["conservation"])

        pos = res["position"]
        self.assertAlmostEqual(pos["spot_units"], 10_000.0, places=9)
        self.assertAlmostEqual(pos["perp_short_units"], 10_000.0, places=9)
        self.assertLess(abs(pos["net_delta_units"]), 1e-9)
        self.assertEqual(pos["funding_intervals"], 270)

    def test_exact_pnl_and_basis_convergence_decomposition(self) -> None:
        res = run_perp_funding_carry_lab()
        pnl = res["pnl"]

        self.assertAlmostEqual(pnl["spot_pnl_usd"], 120_000.0, places=6)
        self.assertAlmostEqual(pnl["perp_price_pnl_usd"], -117_000.0, places=6)
        self.assertAlmostEqual(pnl["basis_convergence_pnl_usd"], 3_000.0, places=6)
        self.assertAlmostEqual(
            pnl["spot_pnl_usd"] + pnl["perp_price_pnl_usd"],
            pnl["basis_convergence_pnl_usd"],
            places=6,
        )

        self.assertAlmostEqual(pnl["funding_pnl_usd"], 32_400.0, places=6)
        self.assertAlmostEqual(pnl["trading_fees_usd"], 800.0, places=6)
        self.assertAlmostEqual(pnl["borrow_financing_cost_usd"], 0.0, places=6)

        expected_total = (
            pnl["spot_pnl_usd"]
            + pnl["perp_price_pnl_usd"]
            + pnl["funding_pnl_usd"]
            - pnl["trading_fees_usd"]
            - pnl["borrow_financing_cost_usd"]
        )
        self.assertAlmostEqual(pnl["total_pnl_usd"], expected_total, places=6)
        self.assertAlmostEqual(pnl["total_pnl_usd"], 34_600.0, places=6)

    def test_annualized_carry_and_liquidation_buffer(self) -> None:
        cfg = PerpFundingCarryConfig()
        res = run_perp_funding_carry_lab(cfg)

        self.assertAlmostEqual(
            res["yield_metrics"]["annualized_funding_apr"],
            cfg.funding_rate_8h * 3.0 * 365.0,
            places=12,
        )
        self.assertAlmostEqual(res["yield_metrics"]["annualized_funding_apr"], 0.1314, places=12)

        liq = res["liquidation"]
        expected_liq = cfg.entry_perp_price * (1.0 + 1.0 / cfg.leverage) / (
            1.0 + cfg.maintenance_margin_rate
        )
        self.assertAlmostEqual(liq["liquidation_price"], expected_liq, places=6)
        self.assertGreater(liq["entry_liquidation_buffer_pct"], 0.40)
        self.assertGreater(liq["exit_liquidation_buffer_pct"], 0.25)
        self.assertFalse(liq["liquidated_at_exit"])

    def test_negative_funding_regime_detection_and_stress(self) -> None:
        res = run_perp_funding_carry_lab()
        self.assertFalse(res["yield_metrics"]["is_negative_funding_regime"])

        stress = res["negative_funding_stress"]
        self.assertTrue(stress["is_negative_funding_regime"])
        self.assertLess(stress["stress_funding_rate_8h"], 0.0)
        self.assertLess(stress["stress_funding_pnl_usd"], 0.0)
        self.assertTrue(stress["carry_turned_negative"])
        self.assertLess(stress["stress_total_pnl_usd"], 0.0)

        # Direct negative-funding regime configuration
        neg_cfg = PerpFundingCarryConfig(funding_rate_8h=-0.00015, spot_borrow_apr=0.02)
        neg_res = run_perp_funding_carry_lab(neg_cfg)
        self.assertTrue(neg_res["conservation"]["all_conserved"])
        self.assertTrue(neg_res["yield_metrics"]["is_negative_funding_regime"])
        self.assertLess(neg_res["pnl"]["funding_pnl_usd"], 0.0)
        self.assertLess(neg_res["pnl"]["total_pnl_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
