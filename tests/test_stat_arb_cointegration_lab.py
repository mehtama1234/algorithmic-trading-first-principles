"""Unit tests for the pure-Python Stat-Arb & Cointegration Microstructure Lab."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import unittest

from labs.stat_arb_cointegration_lab import (
    SCHEMA_VERSION,
    SOURCE_REPO,
    TARGET_ENTRYPOINT,
    StatArbCostModel,
    augmented_dickey_fuller_test,
    build_pair_universe,
    engle_granger_cointegration_test,
    estimate_ou_half_life,
    evaluate_pair_candidate,
    export_stat_arb_cointegration_for_investing_os,
    fit_ols_hedge_ratio,
    kalman_filter_hedge_ratio,
    mackinnon_eg_critical_values,
    run_stat_arb_oos_backtest,
    simulate_ou_process,
    verify_cost_monotonicity,
    verify_kalman_hedge_tracking,
    verify_ou_half_life_recovery,
)


class TestEngleGrangerAndADF(unittest.TestCase):
    def test_module_contract_constants(self) -> None:
        self.assertEqual(SOURCE_REPO, "algorithmic-trading-first-principles")
        self.assertEqual(SCHEMA_VERSION, "algo_trading.stat_arb_cointegration.v1")
        self.assertEqual(
            TARGET_ENTRYPOINT,
            "investments.investment_analysis.investing_os.cross_repo_pipeline."
            "run_unified_three_repo_pipeline",
        )

    def test_mackinnon_critical_values_ordering_and_finite_sample_convergence(self) -> None:
        cv_small = mackinnon_eg_critical_values(50, n_vars=2)
        cv_large = mackinnon_eg_critical_values(500, n_vars=2)
        self.assertLess(cv_small["critical_value_1pct"], cv_small["critical_value_5pct"])
        self.assertLess(cv_small["critical_value_5pct"], cv_small["critical_value_10pct"])
        self.assertLess(cv_small["critical_value_10pct"], 0.0)
        # Finite-sample critical values are more negative for smaller T
        self.assertLess(cv_small["critical_value_5pct"], cv_large["critical_value_5pct"])
        self.assertAlmostEqual(cv_large["critical_value_5pct"], -3.35, delta=0.05)

    def test_engle_granger_detects_cointegrated_pair_and_recovers_beta(self) -> None:
        rng = random.Random(101)
        n = 400
        x = [100.0]
        for _ in range(1, n):
            x.append(x[-1] * math.exp(0.012 * rng.gauss(0.0, 1.0)))
        spread = simulate_ou_process(n_bars=n, half_life=4.0, mu=0.0, sigma=2.5, seed=102)
        y = [7.5 + 1.40 * x[t] + spread[t] for t in range(n)]

        res = engle_granger_cointegration_test(y, x, lag_order=1)
        self.assertTrue(res["is_cointegrated"])
        self.assertLess(res["adf_stat"], res["critical_value_5pct"])
        self.assertAlmostEqual(res["beta"], 1.40, delta=0.08)
        self.assertGreater(res["r_squared"], 0.80)

        # Also verify lag_order=0 and lag_order=2 execute cleanly
        res_p0 = engle_granger_cointegration_test(y, x, lag_order=0)
        res_p2 = engle_granger_cointegration_test(y, x, lag_order=2)
        self.assertTrue(res_p0["is_cointegrated"])
        self.assertTrue(res_p2["is_cointegrated"])

    def test_engle_granger_rejects_independent_random_walks(self) -> None:
        rng = random.Random(2026)
        n = 300
        x = [100.0]
        y = [105.0]
        for _ in range(1, n):
            x.append(x[-1] * math.exp(0.015 * rng.gauss(0.0, 1.0)))
            y.append(y[-1] * math.exp(0.015 * rng.gauss(0.0, 1.0)))

        res = engle_granger_cointegration_test(y, x, lag_order=1)
        self.assertFalse(res["is_cointegrated"])
        self.assertGreaterEqual(res["adf_stat"], res["critical_value_5pct"])

    def test_ols_rejects_zero_variance_regressor(self) -> None:
        x = [100.0] * 30
        y = [float(i) for i in range(30)]
        with self.assertRaises(ValueError):
            fit_ols_hedge_ratio(y, x)


class TestOUHalfLife(unittest.TestCase):
    def test_ou_half_life_recovery_across_multiple_true_half_lives(self) -> None:
        report = verify_ou_half_life_recovery(
            true_half_lives=(5.0, 10.0, 20.0),
            n_bars=8000,
            seed=2026,
            max_rel_error=0.25,
        )
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["cases"]), 3)
        for case in report["cases"]:
            self.assertTrue(case["is_mean_reverting"])
            self.assertTrue(case["passed"])
            self.assertIsNotNone(case["estimated_half_life"])
            self.assertLessEqual(case["relative_error"], 0.25)

    def test_ou_handles_non_mean_reverting_spreads_cleanly(self) -> None:
        # Pure explosive / diverging deterministic trend
        diverging = [1.05 ** t for t in range(80)]
        est_div = estimate_ou_half_life(diverging)
        self.assertFalse(est_div["is_mean_reverting"])
        self.assertIsNone(est_div["half_life"])
        self.assertGreaterEqual(est_div["phi"], 1.0)

        # Constant zero-variance spread
        flat = [5.0] * 40
        est_flat = estimate_ou_half_life(flat)
        self.assertFalse(est_flat["is_mean_reverting"])
        self.assertIsNone(est_flat["half_life"])

    def test_ou_generator_isolated_from_global_random(self) -> None:
        random.seed(1)
        s1 = simulate_ou_process(n_bars=50, half_life=8.0, seed=777)
        random.seed(999999)
        s2 = simulate_ou_process(n_bars=50, half_life=8.0, seed=777)
        self.assertEqual(s1, s2)


class TestKalmanFilterHedgeRatio(unittest.TestCase):
    def test_kalman_tracks_static_and_drifting_hedge_ratios(self) -> None:
        report = verify_kalman_hedge_tracking(n_bars=400, seed=2026)
        self.assertTrue(report["static_tracking_passed"])
        self.assertTrue(report["drifting_tracking_passed"])
        self.assertTrue(report["passed"])
        self.assertLess(report["static_beta_rmse"], 0.08)
        self.assertLess(report["drifting_kalman_oos_beta_rmse"], 0.08)
        self.assertGreater(report["kalman_rmse_improvement_ratio"], 2.0)

    def test_kalman_filter_is_strictly_causal(self) -> None:
        universe = build_pair_universe(n_bars=200, seed=2026)
        y = list(universe[0]["y"])
        x = list(universe[0]["x"])
        cut = 120

        kf_orig = kalman_filter_hedge_ratio(y, x, process_noise_q=1e-4, obs_noise_r=4.0)

        # Severely perturb future prices after `cut`
        y_perturbed = list(y)
        for t in range(cut, len(y_perturbed)):
            y_perturbed[t] += 500.0
        kf_pert = kalman_filter_hedge_ratio(y_perturbed, x, process_noise_q=1e-4, obs_noise_r=4.0)

        self.assertEqual(kf_orig["alphas"][:cut], kf_pert["alphas"][:cut])
        self.assertEqual(kf_orig["betas"][:cut], kf_pert["betas"][:cut])
        self.assertEqual(kf_orig["predicted_betas"][:cut], kf_pert["predicted_betas"][:cut])
        self.assertEqual(
            kf_orig["standardized_innovations"][:cut],
            kf_pert["standardized_innovations"][:cut],
        )


class TestBacktesterMicrostructureAndStopLoss(unittest.TestCase):
    def test_cost_model_fail_closed_validation(self) -> None:
        with self.assertRaises(ValueError):
            StatArbCostModel(spread_bps=-1.0)
        with self.assertRaises(ValueError):
            StatArbCostModel(latency_slippage_bps=float("nan"))
        with self.assertRaises(ValueError):
            StatArbCostModel(borrow_bps_annual=float("inf"))
        with self.assertRaises(ValueError):
            StatArbCostModel(spread_bps=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            StatArbCostModel(entry_z=1.0, exit_z=1.0)
        with self.assertRaises(ValueError):
            StatArbCostModel(entry_z=2.0, stop_loss_z=1.5)
        with self.assertRaises(ValueError):
            StatArbCostModel(breakdown_adf_threshold=0.5)
        with self.assertRaises(ValueError):
            StatArbCostModel(z_lookback=2)
        with self.assertRaises(ValueError):
            StatArbCostModel(adf_rolling_window=10)
        with self.assertRaises(ValueError):
            StatArbCostModel(periods_per_year=0)

    def test_oos_backtest_accounting_conservation_and_no_lookahead_in_sample(self) -> None:
        universe = build_pair_universe(n_bars=600, seed=2026)
        pair = universe[0]
        bt = run_stat_arb_oos_backtest(pair["y"], pair["x"], train_ratio=0.5, use_kalman=True)

        # Exact PnL accounting conservation: gross - exec - borrow == net
        reconstructed_net = bt["gross_pnl_sum"] - bt["total_exec_cost"] - bt["total_borrow_cost"]
        self.assertAlmostEqual(reconstructed_net, bt["net_pnl_sum"], places=12)
        self.assertGreater(bt["n_trades"], 0)
        self.assertGreater(bt["bars_in_market"], 0)
        self.assertGreater(bt["total_exec_cost"], 0.0)
        self.assertGreater(bt["total_borrow_cost"], 0.0)

        # Perturbing OOS prices must NOT alter in-sample Engle-Granger/OU calibration
        y_mod = list(pair["y"])
        split = len(y_mod) // 2
        for t in range(split, len(y_mod)):
            y_mod[t] *= 1.5
        bt_mod = run_stat_arb_oos_backtest(y_mod, pair["x"], train_ratio=0.5, use_kalman=True)
        self.assertEqual(bt["in_sample_eg"], bt_mod["in_sample_eg"])
        self.assertEqual(bt["in_sample_ou"], bt_mod["in_sample_ou"])

    def test_strict_cost_monotonicity_borrow_and_latency(self) -> None:
        universe = build_pair_universe(n_bars=600, seed=2026)
        pair = universe[0]
        mono = verify_cost_monotonicity(pair["y"], pair["x"], train_ratio=0.5)
        self.assertTrue(mono["borrow_monotonic_decreasing"])
        self.assertTrue(mono["latency_monotonic_decreasing"])
        self.assertTrue(mono["passed"])

    def test_structural_break_triggers_breakdown_stop_loss(self) -> None:
        universe = build_pair_universe(n_bars=600, seed=2026)
        break_pair = next(p for p in universe if p["pair_id"] == "decoy_structural_break_pair")
        bt = run_stat_arb_oos_backtest(
            break_pair["y"],
            break_pair["x"],
            train_ratio=0.5,
            use_kalman=False,
        )
        self.assertTrue(bt["in_sample_eg"]["is_cointegrated"])
        self.assertTrue(bt["breakdown_halted"])
        self.assertGreaterEqual(bt["stop_loss_triggers"], 1)
        self.assertIsNotNone(bt["breakdown_reason"])

    def test_kalman_oos_adf_rejects_independent_pure_random_walks_without_inflation(self) -> None:
        # Regression: under use_kalman=True, oos_spread_adf must test independent OOS
        # Engle-Granger residuals rather than whitened 1-step Kalman innovations.
        cost_model = StatArbCostModel()
        oos_adf_passes = 0
        false_promotions = 0
        n_trials = 50
        n_bars = 400

        for i in range(n_trials):
            rng = random.Random(50000 + i)
            x = [100.0]
            y = [105.0]
            for _ in range(1, n_bars):
                if i % 2 == 0:
                    x.append(x[-1] * math.exp(0.015 * rng.gauss(0.0, 1.0)))
                    y.append(y[-1] * math.exp(0.015 * rng.gauss(0.0, 1.0)))
                else:
                    x.append(x[-1] + 1.5 * rng.gauss(0.0, 1.0))
                    y.append(y[-1] + 1.5 * rng.gauss(0.0, 1.0))

            ev = evaluate_pair_candidate(
                {
                    "pair_id": f"rw_kalman_regression_{i}",
                    "category": "decoy",
                    "description": "Independent pure random walk pair.",
                    "use_kalman": True,
                    "y": y,
                    "x": x,
                },
                cost_model=cost_model,
                train_ratio=0.5,
            )
            if ev["gate_checks"]["oos_spread_adf_passed"]:
                oos_adf_passes += 1
            if ev["promoted"]:
                false_promotions += 1

        # Nominal 5% critical value should yield <= 6/50 OOS ADF passes (not ~88%)
        self.assertLessEqual(oos_adf_passes, 6)
        self.assertEqual(false_promotions, 0)


class TestExportDeterminismDecoyRejectionAndCLI(unittest.TestCase):
    def test_zero_arg_export_all_gates_passed_and_fast(self) -> None:
        t0 = time.perf_counter()
        payload = export_stat_arb_cointegration_for_investing_os()
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 1.0)
        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
        self.assertEqual(payload["source_repo"], SOURCE_REPO)
        self.assertEqual(payload["target_entrypoint"], TARGET_ENTRYPOINT)

        gs = payload["gate_summary"]
        expected_keys = {
            "cointegrated_pairs_passed_adf",
            "cointegrated_pairs_profitable_oos_net",
            "decoys_tested",
            "decoys_rejected",
            "decoy_rejection_rate",
            "ou_half_life_recovery_passed",
            "kalman_hedge_tracking_passed",
            "breakdown_stop_loss_verified",
            "cost_monotonicity_verified",
            "all_gates_passed",
        }
        self.assertEqual(set(gs.keys()), expected_keys)
        self.assertTrue(gs["cointegrated_pairs_passed_adf"])
        self.assertTrue(gs["cointegrated_pairs_profitable_oos_net"])
        self.assertEqual(gs["decoys_tested"], 3)
        self.assertEqual(gs["decoys_rejected"], 3)
        self.assertEqual(gs["decoy_rejection_rate"], 1.0)
        self.assertTrue(gs["ou_half_life_recovery_passed"])
        self.assertTrue(gs["kalman_hedge_tracking_passed"])
        self.assertTrue(gs["breakdown_stop_loss_verified"])
        self.assertTrue(gs["cost_monotonicity_verified"])
        self.assertTrue(gs["all_gates_passed"])

    def test_multi_seed_decoy_rejection_and_cointegrated_promotion(self) -> None:
        for seed in (2026, 2027, 2028, 42, 100):
            with self.subTest(seed=seed):
                payload = export_stat_arb_cointegration_for_investing_os(seed=seed)
                gs = payload["gate_summary"]
                self.assertTrue(gs["all_gates_passed"], f"Failed gates on seed={seed}: {gs}")
                self.assertEqual(gs["decoy_rejection_rate"], 1.0)

    def test_byte_for_byte_determinism_isolated_from_global_random(self) -> None:
        random.seed(123)
        p1 = export_stat_arb_cointegration_for_investing_os(seed=2026)
        random.seed(999999)
        p2 = export_stat_arb_cointegration_for_investing_os(seed=2026)
        self.assertEqual(json.dumps(p1, sort_keys=True), json.dumps(p2, sort_keys=True))

    def test_fail_closed_invalid_inputs_across_public_apis(self) -> None:
        with self.assertRaises(ValueError):
            augmented_dickey_fuller_test([1.0, float("nan")] * 15)
        with self.assertRaises(ValueError):
            engle_granger_cointegration_test([1.0] * 25, [1.0] * 24)
        with self.assertRaises(ValueError):
            estimate_ou_half_life([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            kalman_filter_hedge_ratio([1.0] * 20, [1.0] * 20, process_noise_q=0.0)
        with self.assertRaises(ValueError):
            export_stat_arb_cointegration_for_investing_os(train_ratio=0.95)
        with self.assertRaises(ValueError):
            export_stat_arb_cointegration_for_investing_os(seed=True)  # type: ignore[arg-type]

    def test_cli_compact_and_output_round_trip(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        script_path = repo_root / "labs" / "stat_arb_cointegration_lab.py"

        proc = subprocess.run(
            [sys.executable, str(script_path), "--compact", "--seed", "2026"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        stdout_lines = [line for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual(len(stdout_lines), 1)
        parsed = json.loads(stdout_lines[0])
        self.assertTrue(parsed["gate_summary"]["all_gates_passed"])

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "nested" / "stat_arb_export.json"
            subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "--compact",
                    "--seed",
                    "2026",
                    "--output",
                    str(out_file),
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(out_file.exists())
            file_payload = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(
                json.dumps(parsed, sort_keys=True),
                json.dumps(file_payload, sort_keys=True),
            )


if __name__ == "__main__":
    unittest.main()
