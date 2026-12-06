"""Unit tests for labs/purged_walkforward_alpha_suite.py.

Verifies:
1. Cost-drag monotonicity (higher spread/slippage/commission strictly lowers net return).
2. Deterministic reproducibility across repeated runs and isolation from global PRNG state.
3. Purged & embargoed walk-forward fold accounting and net performance metric math.
4. JSON contract validity for Investing OS's ``run_unified_three_repo_pipeline``.
"""

from __future__ import annotations

import json
import random
import unittest

from labs.purged_walkforward_alpha_suite import (
    SCHEMA_VERSION,
    SOURCE_REPO,
    MicrostructureCostModel,
    compute_performance_metrics,
    export_alpha_candidates_for_investing_os,
    generate_low_vol_defensive_returns,
    generate_overfit_noise_control_returns,
    generate_pead_earnings_drift_returns,
    generate_quality_fcf_momentum_returns,
    run_purged_walkforward_evaluation,
)


class TestMicrostructureCostDragMonotonicity(unittest.TestCase):
    def test_higher_spread_strictly_lowers_net_return(self) -> None:
        variants = generate_quality_fcf_momentum_returns(n_periods=120, seed=101)
        spread_levels = [0.0, 5.0, 15.0, 40.0, 100.0]
        net_total_returns: list[float] = []
        net_cagrs: list[float] = []

        for spread_bps in spread_levels:
            cm = MicrostructureCostModel(
                spread_bps=spread_bps,
                slippage_bps=10.0,
                commission_bps=2.0,
                turnover_per_period=0.20,
            )
            res = run_purged_walkforward_evaluation(variants, cost_model=cm, n_folds=5)
            net_total_returns.append(res["net_metrics"]["total_return"])
            net_cagrs.append(res["net_metrics"]["cagr"])

        for prev, curr in zip(net_total_returns, net_total_returns[1:]):
            self.assertGreater(prev, curr, "Higher spread_bps must strictly lower net total return")
        for prev, curr in zip(net_cagrs, net_cagrs[1:]):
            self.assertGreater(prev, curr, "Higher spread_bps must strictly lower net CAGR")

    def test_higher_slippage_and_commission_strictly_lower_net_return(self) -> None:
        variants = generate_pead_earnings_drift_returns(n_periods=120, seed=202)
        low_cost = MicrostructureCostModel(
            spread_bps=8.0, slippage_bps=5.0, commission_bps=1.0, turnover_per_period=0.25
        )
        mid_cost = MicrostructureCostModel(
            spread_bps=8.0, slippage_bps=25.0, commission_bps=1.0, turnover_per_period=0.25
        )
        high_cost = MicrostructureCostModel(
            spread_bps=8.0, slippage_bps=25.0, commission_bps=15.0, turnover_per_period=0.25
        )

        res_low = run_purged_walkforward_evaluation(variants, cost_model=low_cost, n_folds=5)
        res_mid = run_purged_walkforward_evaluation(variants, cost_model=mid_cost, n_folds=5)
        res_high = run_purged_walkforward_evaluation(variants, cost_model=high_cost, n_folds=5)

        self.assertGreater(res_low["net_metrics"]["total_return"], res_mid["net_metrics"]["total_return"])
        self.assertGreater(res_mid["net_metrics"]["total_return"], res_high["net_metrics"]["total_return"])
        self.assertGreater(res_low["net_metrics"]["cagr"], res_mid["net_metrics"]["cagr"])
        self.assertGreater(res_mid["net_metrics"]["cagr"], res_high["net_metrics"]["cagr"])

    def test_export_cost_drag_monotonicity_across_all_strategies(self) -> None:
        low_payload = export_alpha_candidates_for_investing_os(
            spread_bps=4.0, slippage_bps=5.0, commission_bps=1.0
        )
        high_payload = export_alpha_candidates_for_investing_os(
            spread_bps=25.0, slippage_bps=35.0, commission_bps=5.0
        )

        low_by_name = {h["name"]: h for h in low_payload["candidate_hypotheses"]}
        high_by_name = {h["name"]: h for h in high_payload["candidate_hypotheses"]}

        for name in ("quality_fcf_momentum", "pead_earnings_drift", "low_vol_defensive"):
            self.assertGreater(
                low_by_name[name]["walkforward_summary"]["net_cagr"],
                high_by_name[name]["walkforward_summary"]["net_cagr"],
                f"Expected higher spread+slippage to strictly lower net CAGR for {name}",
            )
            self.assertGreater(
                high_by_name[name]["walkforward_summary"]["cost_drag_cagr_delta"],
                low_by_name[name]["walkforward_summary"]["cost_drag_cagr_delta"],
            )

    def test_negative_cost_parameters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MicrostructureCostModel(spread_bps=-1.0)
        with self.assertRaises(ValueError):
            MicrostructureCostModel(slippage_bps=-0.5)
        with self.assertRaises(ValueError):
            MicrostructureCostModel(turnover_per_period=-0.1)


class TestDeterministicReproducibility(unittest.TestCase):
    def test_export_is_byte_for_byte_deterministic(self) -> None:
        p1 = export_alpha_candidates_for_investing_os(seed=2026)
        # Perturb global PRNG state to prove full isolation
        random.seed(999999)
        _ = [random.random() for _ in range(50)]
        p2 = export_alpha_candidates_for_investing_os(seed=2026)

        self.assertEqual(
            json.dumps(p1, sort_keys=True),
            json.dumps(p2, sort_keys=True),
        )

    def test_different_seeds_produce_distinct_series(self) -> None:
        a = generate_quality_fcf_momentum_returns(n_periods=60, seed=101)
        b = generate_quality_fcf_momentum_returns(n_periods=60, seed=102)
        self.assertNotEqual(a, b)

        c = generate_low_vol_defensive_returns(n_periods=60, seed=303)
        d = generate_low_vol_defensive_returns(n_periods=60, seed=304)
        self.assertNotEqual(c, d)

        e = generate_overfit_noise_control_returns(n_periods=60, seed=404)
        f = generate_overfit_noise_control_returns(n_periods=60, seed=405)
        self.assertNotEqual(e, f)


class TestPurgedWalkForwardAndMetrics(unittest.TestCase):
    def test_purge_and_embargo_bar_accounting(self) -> None:
        variants = generate_low_vol_defensive_returns(n_periods=100, seed=303)
        cm = MicrostructureCostModel()
        res = run_purged_walkforward_evaluation(
            variants, cost_model=cm, n_folds=5, purge_bars=2, embargo_bars=3
        )
        self.assertEqual(res["n_folds"], 5)
        for fold in res["folds"]:
            total_bars = fold["train_bars"] + fold["test_bars"] + fold["purged_and_embargoed_bars"]
            self.assertEqual(total_bars, 100)
            if fold["fold"] == 1:
                self.assertEqual(fold["purged_and_embargoed_bars"], 3)
            elif fold["fold"] == 5:
                self.assertEqual(fold["purged_and_embargoed_bars"], 2)
            else:
                self.assertEqual(fold["purged_and_embargoed_bars"], 5)

    def test_performance_metrics_exact_drawdown_and_cagr(self) -> None:
        # Equity path: 1.0 -> 1.10 -> 0.88 (20% drawdown from 1.10) -> 1.10
        returns = [0.10, -0.20, 0.25]
        metrics = compute_performance_metrics(returns, periods_per_year=3.0)
        self.assertAlmostEqual(metrics["total_return"], 0.10, places=6)
        self.assertAlmostEqual(metrics["cagr"], 0.10, places=6)
        self.assertAlmostEqual(metrics["max_drawdown"], 0.20, places=6)

        wipeout = compute_performance_metrics([0.05, -1.0, 0.10], periods_per_year=12.0)
        self.assertEqual(wipeout["max_drawdown"], 1.0)
        self.assertEqual(wipeout["cagr"], -1.0)

    def test_canonical_strategies_outperform_overfit_noise_control(self) -> None:
        payload = export_alpha_candidates_for_investing_os()
        by_name = {h["name"]: h["walkforward_summary"] for h in payload["candidate_hypotheses"]}

        noise = by_name["overfit_noise_control"]
        self.assertLess(noise["net_sharpe"], 0.50)
        self.assertGreaterEqual(noise["pbo"], 0.40)

        for canonical in ("quality_fcf_momentum", "pead_earnings_drift", "low_vol_defensive"):
            self.assertGreater(by_name[canonical]["net_sharpe"], 0.50)
            self.assertGreater(by_name[canonical]["net_cagr"], 0.0)
            self.assertLessEqual(by_name[canonical]["pbo"], 0.35)
            self.assertGreater(by_name[canonical]["net_sharpe"], noise["net_sharpe"])


class TestInvestingOSJsonContract(unittest.TestCase):
    def test_json_roundtrip_and_pipeline_contract(self) -> None:
        payload = export_alpha_candidates_for_investing_os()
        serialized = json.dumps(payload)
        parsed = json.loads(serialized)

        self.assertEqual(parsed, payload)
        self.assertEqual(parsed["schema_version"], SCHEMA_VERSION)
        self.assertEqual(parsed["source_repo"], SOURCE_REPO)

        candidates = parsed["candidate_hypotheses"]
        self.assertIsInstance(candidates, list)
        self.assertEqual(
            [c["name"] for c in candidates],
            [
                "quality_fcf_momentum",
                "pead_earnings_drift",
                "low_vol_defensive",
                "overfit_noise_control",
            ],
        )

        required_pipeline_keys = {
            "name",
            "source_repo",
            "strategy_returns_by_variant",
            "n_folds",
            "purge_bars",
            "embargo_bars",
            "periods_per_year",
            "round_trip_cost_bps",
            "turnover_per_period",
            "walkforward_summary",
        }
        required_summary_keys = {
            "net_sharpe",
            "net_cagr",
            "net_max_drawdown",
            "net_total_return",
            "gross_cagr",
            "cost_drag_cagr_delta",
            "pbo",
            "positive_fold_ratio",
        }

        for cand in candidates:
            self.assertTrue(required_pipeline_keys.issubset(cand.keys()))
            self.assertEqual(cand["source_repo"], SOURCE_REPO)
            self.assertGreaterEqual(cand["round_trip_cost_bps"], 0.0)
            self.assertGreater(cand["turnover_per_period"], 0.0)

            variants = cand["strategy_returns_by_variant"]
            self.assertIsInstance(variants, dict)
            self.assertGreaterEqual(len(variants), 3)
            lengths = {len(series) for series in variants.values()}
            self.assertEqual(lengths, {120})
            for series in variants.values():
                self.assertTrue(all(isinstance(x, (int, float)) for x in series))

            summary = cand["walkforward_summary"]
            self.assertTrue(required_summary_keys.issubset(summary.keys()))
            self.assertGreaterEqual(summary["net_max_drawdown"], 0.0)
            self.assertLessEqual(summary["net_max_drawdown"], 1.0)
            self.assertGreaterEqual(summary["pbo"], 0.0)
            self.assertLessEqual(summary["pbo"], 1.0)


if __name__ == "__main__":
    unittest.main()
