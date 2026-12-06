"""Unit tests for the pure-Python Meta-Labeling & Bet-Sizing Lab."""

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

from labs.meta_labeling_bet_sizing_lab import (
    SCHEMA_VERSION,
    SOURCE_REPO,
    TARGET_ENTRYPOINT,
    MetaLabelingCostModel,
    TripleBarrierConfig,
    apply_triple_barrier_labeling,
    compute_calibrated_bet_size,
    compute_purged_oos_mda,
    estimate_daily_volatility,
    evaluate_probability_calibration,
    export_meta_labeling_bet_sizing_for_investing_os,
    fit_logistic_meta_model,
    generate_meta_labeling_dataset,
    predict_meta_probabilities,
    purged_kfold_splits,
    run_meta_labeling_oos_backtest,
    select_features_via_train_purged_mda,
    summarize_triple_barrier_events,
    verify_purged_splits_zero_overlap,
)


class TestTripleBarrierLabeling(unittest.TestCase):
    def test_module_contract_constants(self) -> None:
        self.assertEqual(SOURCE_REPO, "algorithmic-trading-first-principles")
        self.assertEqual(SCHEMA_VERSION, "algo_trading.meta_labeling_bet_sizing.v1")
        self.assertEqual(
            TARGET_ENTRYPOINT,
            "investments.investment_analysis.investing_os.cross_repo_pipeline."
            "run_unified_three_repo_pipeline",
        )

    def test_causal_volatility_has_zero_future_leakage(self) -> None:
        rng = random.Random(77)
        prices_a = [100.0]
        for _ in range(1, 80):
            prices_a.append(prices_a[-1] * math.exp(rng.gauss(0.0, 0.01)))

        # Shock future bars strictly after t = 40
        prices_b = list(prices_a)
        for t in range(41, 80):
            prices_b[t] = prices_b[t - 1] * (1.08 if t % 2 == 0 else 0.92)

        vol_a = estimate_daily_volatility(prices_a, lookback=15, min_vol=1e-4)
        vol_b = estimate_daily_volatility(prices_b, lookback=15, min_vol=1e-4)

        self.assertEqual(len(vol_a), len(prices_a))
        for t in range(41):
            self.assertEqual(vol_a[t], vol_b[t])
        # Future bars must differ once the shock enters the window
        self.assertNotEqual(vol_a[-1], vol_b[-1])

    def test_triple_barrier_exact_hits_for_long_and_short_paths(self) -> None:
        # Constant volatility = 0.01 -> pt = +2% (1.02), sl = -1% (0.99), vertical = +4 bars
        cfg = TripleBarrierConfig(
            profit_take_mult=2.0,
            stop_loss_mult=1.0,
            vertical_horizon_bars=4,
            vol_lookback=5,
            min_vol=1e-4,
        )
        # Construct deterministic path:
        # Event 0 (t=0, long): hits profit_take at t=2 (102.5)
        # Event 1 (t=5, long): hits stop_loss at t=6 (98.5)
        # Event 2 (t=10, long): stays flat -> hits vertical at t=14 (100.4)
        # Event 3 (t=15, short): drops to 97.5 at t=17 -> short hits profit_take!
        prices = [
            100.0, 100.8, 102.5, 103.0, 103.0,  # 0..4
            100.0, 98.5, 98.0, 99.0, 100.0,     # 5..9
            100.0, 100.3, 100.2, 100.5, 100.4,  # 10..14
            100.0, 99.2, 97.5, 97.0, 97.0,      # 15..19
        ]
        vols = [0.01] * len(prices)
        events = apply_triple_barrier_labeling(
            prices,
            event_indices=[0, 5, 10, 15],
            sides=[1, 1, 1, -1],
            config=cfg,
            volatilities=vols,
        )

        self.assertEqual(len(events), 4)
        self.assertEqual(events[0]["barrier_hit"], "profit_take")
        self.assertEqual(events[0]["exit_idx"], 2)
        self.assertEqual(events[0]["label"], 1)
        self.assertEqual(events[0]["meta_label"], 1)

        self.assertEqual(events[1]["barrier_hit"], "stop_loss")
        self.assertEqual(events[1]["exit_idx"], 6)
        self.assertEqual(events[1]["label"], -1)
        self.assertEqual(events[1]["meta_label"], 0)

        self.assertEqual(events[2]["barrier_hit"], "vertical")
        self.assertEqual(events[2]["exit_idx"], 14)
        self.assertEqual(events[2]["label"], 1)
        self.assertEqual(events[2]["meta_label"], 1)

        self.assertEqual(events[3]["barrier_hit"], "profit_take")
        self.assertEqual(events[3]["exit_idx"], 17)
        self.assertEqual(events[3]["label"], 1)
        self.assertEqual(events[3]["meta_label"], 1)

        summary = summarize_triple_barrier_events(events)
        self.assertTrue(summary["every_event_single_barrier_passed"])
        self.assertTrue(summary["single_barrier_conservation_passed"])
        self.assertEqual(summary["profit_take_count"], 2)
        self.assertEqual(summary["stop_loss_count"], 1)
        self.assertEqual(summary["vertical_count"], 1)
        self.assertEqual(
            summary["profit_take_count"] + summary["stop_loss_count"] + summary["vertical_count"],
            summary["n_events"],
        )

    def test_simulated_dataset_enforces_single_barrier_conservation(self) -> None:
        ds = generate_meta_labeling_dataset(n_bars=1000, seed=2026)
        events = ds["events"]
        summary = summarize_triple_barrier_events(events)
        self.assertTrue(summary["every_event_single_barrier_passed"])
        self.assertTrue(summary["single_barrier_conservation_passed"])
        self.assertEqual(
            summary["profit_take_count"] + summary["stop_loss_count"] + summary["vertical_count"],
            len(events),
        )
        for ev in events:
            self.assertEqual(ev["barriers_hit_count"], 1)
            self.assertIn(ev["barrier_hit"], {"profit_take", "stop_loss", "vertical"})
            self.assertGreater(ev["exit_idx"], ev["entry_idx"])


class TestMetaModelAndBetSizing(unittest.TestCase):
    def test_logistic_meta_model_recovers_signal_and_elastic_net_zeros_noise(self) -> None:
        rng = random.Random(314)
        X: list[list[float]] = []
        y: list[int] = []
        for _ in range(400):
            sig = rng.gauss(0.0, 1.0)
            noise = rng.gauss(0.0, 1.0)
            p_true = 1.0 / (1.0 + math.exp(-2.2 * sig))
            label = 1 if rng.random() < p_true else 0
            X.append([sig, noise])
            y.append(label)

        # Pure L2 IRLS
        model_l2 = fit_logistic_meta_model(X[:200], y[:200], l2_reg=1.0, l1_reg=0.0)
        self.assertTrue(model_l2["converged"])
        self.assertGreater(model_l2["coefficients"][0], 1.0)
        probs = predict_meta_probabilities(model_l2, X[200:])
        self.assertTrue(all(0.0 < p < 1.0 for p in probs))
        acc = sum(1 for p, yt in zip(probs, y[200:]) if (1 if p > 0.5 else 0) == yt) / len(probs)
        self.assertGreater(acc, 0.72)

        # Elastic-Net shrinks independent noise weight to exact 0.0
        model_en = fit_logistic_meta_model(X[:200], y[:200], l2_reg=1.0, l1_reg=0.11)
        self.assertGreater(model_en["coefficients"][0], 0.5)
        self.assertEqual(model_en["coefficients"][1], 0.0)

    def test_calibrated_bet_size_bounds_monotonicity_and_discretization(self) -> None:
        self.assertEqual(compute_calibrated_bet_size(0.0), 0.0)
        self.assertEqual(compute_calibrated_bet_size(0.35), 0.0)
        self.assertEqual(compute_calibrated_bet_size(0.50), 0.0)
        self.assertEqual(compute_calibrated_bet_size(1.0), 1.0)
        self.assertEqual(compute_calibrated_bet_size(0.58, prob_threshold=0.60), 0.0)
        self.assertGreater(compute_calibrated_bet_size(0.65, prob_threshold=0.60), 0.0)

        grid = [k / 200.0 for k in range(201)]
        sizes = [compute_calibrated_bet_size(p) for p in grid]
        for s in sizes:
            self.assertGreaterEqual(s, 0.0)
            self.assertLessEqual(s, 1.0)
        for i in range(len(sizes) - 1):
            self.assertLessEqual(sizes[i], sizes[i + 1] + 1e-12)

        # Discretization check
        stepped = compute_calibrated_bet_size(0.75, step_size=0.1)
        self.assertAlmostEqual(stepped * 10.0, round(stepped * 10.0), places=9)

    def test_oos_backtest_improves_net_f1_and_sharpe_with_exact_cost_conservation(self) -> None:
        ds = generate_meta_labeling_dataset(n_bars=1000, seed=2026)
        # Use informative features for OOS backtest
        X_inf = [row[:3] for row in ds["feature_matrix"]]
        low_cost = MetaLabelingCostModel(spread_bps=4.0, slippage_bps=3.0, commission_bps=1.0)
        high_cost = MetaLabelingCostModel(spread_bps=16.0, slippage_bps=10.0, commission_bps=4.0)

        res_low = run_meta_labeling_oos_backtest(ds["events"], X_inf, cost_model=low_cost)
        res_high = run_meta_labeling_oos_backtest(ds["events"], X_inf, cost_model=high_cost)

        self.assertGreater(res_low["meta_labeled_fixed"]["f1"], res_low["raw_primary"]["f1"])
        self.assertGreater(
            res_low["meta_labeled_fixed"]["net_sharpe"],
            res_low["raw_primary"]["net_sharpe"],
        )
        self.assertGreater(
            res_low["meta_labeled_calibrated"]["net_sharpe"],
            res_low["raw_primary"]["net_sharpe"],
        )
        self.assertTrue(res_low["cost_accounting_conserved_passed"])
        self.assertLess(res_low["max_cost_conservation_error"], 1e-12)
        self.assertTrue(res_low["calibration"]["bet_sizing_bounds_and_monotonicity_passed"])
        self.assertGreater(res_low["calibration"]["brier_skill_score"], 0.0)

        # Higher transaction costs must strictly reduce net return on raw strategy
        self.assertLess(
            res_high["raw_primary"]["net_total_return"],
            res_low["raw_primary"]["net_total_return"],
        )

    def test_evaluate_probability_calibration_structure(self) -> None:
        probs = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9]
        y_true = [0, 0, 0, 1, 1, 1]
        cal = evaluate_probability_calibration(probs, y_true, n_bins=5)
        self.assertLess(cal["brier_score"], cal["naive_brier_score"])
        self.assertGreater(cal["brier_skill_score"], 0.0)
        self.assertTrue(cal["bet_sizing_bounds_and_monotonicity_passed"])
        self.assertEqual(len(cal["bins"]), 5)


class TestPurgedCVAndMDAPruning(unittest.TestCase):
    def test_purged_kfold_enforces_zero_overlap_and_embargo(self) -> None:
        # Overlapping 10-bar events spaced every 3 bars
        events = [{"entry_idx": i * 3, "exit_idx": i * 3 + 10} for i in range(60)]
        splits = purged_kfold_splits(events, n_splits=5, embargo_bars=6)
        self.assertEqual(len(splits), 5)

        check = verify_purged_splits_zero_overlap(events, splits, embargo_bars=6)
        self.assertTrue(check["purged_cv_zero_overlap_passed"])
        self.assertEqual(check["overlap_violations"], 0)
        self.assertEqual(check["embargo_violations"], 0)
        # Overlapping events MUST actually have been purged
        self.assertGreater(check["total_purged_events"], 0)

    def test_purged_oos_mda_prunes_100pct_noise_and_retains_informative(self) -> None:
        ds = generate_meta_labeling_dataset(n_bars=1000, seed=2026)
        mda = compute_purged_oos_mda(
            ds["events"],
            ds["feature_matrix"],
            ds["feature_names"],
            n_splits=5,
            embargo_bars=5,
            l2_reg=1.0,
            l1_reg=0.11,
            n_repeats=5,
            seed=2026,
        )
        self.assertTrue(mda["purged_cv_verification"]["purged_cv_zero_overlap_passed"])
        for nf in ds["noise_features"]:
            self.assertLessEqual(mda["mda_scores"][nf], 0.0)
            self.assertIn(nf, mda["pruned_features"])
            self.assertNotIn(nf, mda["retained_features"])
        for inf in ds["informative_features"]:
            self.assertGreater(mda["mda_scores"][inf], 0.0)
            self.assertIn(inf, mda["retained_features"])
            self.assertNotIn(inf, mda["pruned_features"])


class TestExportDeterminismFailClosedAndCLI(unittest.TestCase):
    def test_zero_arg_export_fast_and_all_gates_pass(self) -> None:
        t0 = time.perf_counter()
        payload = export_meta_labeling_bet_sizing_for_investing_os()
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 1.0)
        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
        self.assertEqual(payload["source_repo"], SOURCE_REPO)
        self.assertEqual(payload["target_entrypoint"], TARGET_ENTRYPOINT)

        gs = payload["gate_summary"]
        self.assertTrue(gs["every_event_single_barrier_passed"])
        self.assertTrue(gs["meta_improves_net_f1_passed"])
        self.assertTrue(gs["meta_improves_net_sharpe_passed"])
        self.assertTrue(gs["bet_sizing_bounds_and_monotonicity_passed"])
        self.assertTrue(gs["purged_cv_zero_overlap_passed"])
        self.assertTrue(gs["noise_features_mda_nonpositive_passed"])
        self.assertEqual(gs["noise_features_tested"], 3)
        self.assertEqual(gs["noise_features_pruned"], 3)
        self.assertEqual(gs["noise_pruning_rate"], 1.0)
        self.assertTrue(gs["informative_features_retained_passed"])
        self.assertTrue(gs["cost_accounting_conserved_passed"])
        self.assertTrue(gs["all_gates_passed"])

    def test_train_slice_mda_feature_selection_has_zero_holdout_leakage(self) -> None:
        ds = generate_meta_labeling_dataset(n_bars=1000, seed=2026)
        events = ds["events"]
        X_all = ds["feature_matrix"]
        feature_names = ds["feature_names"]
        rt_cost = MetaLabelingCostModel().round_trip_cost_rate
        net_labels = [1 if (float(ev["gross_return"]) - rt_cost) > 0.0 else 0 for ev in events]

        train_ratio = 0.55
        split_idx = int(len(events) * train_ratio)

        base = select_features_via_train_purged_mda(
            events,
            X_all,
            feature_names,
            labels=net_labels,
            train_ratio=train_ratio,
            n_splits=5,
            embargo_bars=5,
            l2_reg=1.0,
            l1_reg=0.08,
            n_repeats=5,
            seed=2026,
        )

        # Adversarially perturb ALL holdout features, gross returns, and labels:
        # make noise features perfect predictors in holdout and zero out informative features.
        events_perturbed = [dict(ev) for ev in events]
        X_perturbed = [list(row) for row in X_all]
        labels_perturbed = list(net_labels)
        for i in range(split_idx, len(events)):
            flipped = 1 - net_labels[i]
            labels_perturbed[i] = flipped
            events_perturbed[i]["gross_return"] = 0.25 if flipped == 1 else -0.25
            X_perturbed[i] = [
                0.0,
                0.0,
                0.0,
                100.0 if flipped == 1 else -100.0,
                50.0 if flipped == 1 else -50.0,
                25.0 if flipped == 1 else -25.0,
            ]

        perturbed = select_features_via_train_purged_mda(
            events_perturbed,
            X_perturbed,
            feature_names,
            labels=labels_perturbed,
            train_ratio=train_ratio,
            n_splits=5,
            embargo_bars=5,
            l2_reg=1.0,
            l1_reg=0.08,
            n_repeats=5,
            seed=2026,
        )

        self.assertEqual(base["selected_features_for_oos"], perturbed["selected_features_for_oos"])
        self.assertEqual(base["mda_scores"], perturbed["mda_scores"])
        self.assertEqual(base["retained_features"], perturbed["retained_features"])
        self.assertEqual(base["pruned_features"], perturbed["pruned_features"])
        self.assertEqual(base["n_train_events_for_mda"], perturbed["n_train_events_for_mda"])
        self.assertLess(base["n_train_events_for_mda"], split_idx)
        self.assertTrue(base["purged_cv_verification"]["purged_cv_zero_overlap_passed"])

        # Export must expose train_mda_pruning and wire its selected_features_for_oos into OOS backtest
        payload = export_meta_labeling_bet_sizing_for_investing_os(seed=2026)
        self.assertIn("train_mda_pruning", payload)
        self.assertEqual(
            payload["raw_vs_meta_comparison"]["selected_features_for_oos"],
            payload["train_mda_pruning"]["selected_features_for_oos"],
        )
        self.assertEqual(
            payload["train_mda_pruning"]["selected_features_for_oos"],
            base["selected_features_for_oos"],
        )

    def test_multi_seed_stability(self) -> None:
        for seed in (2026, 2027, 2028, 42, 100, 202, 2029):
            payload = export_meta_labeling_bet_sizing_for_investing_os(seed=seed)
            gs = payload["gate_summary"]
            self.assertTrue(
                gs["all_gates_passed"],
                f"Seed {seed} failed gates: {gs}",
            )
            self.assertEqual(gs["noise_pruning_rate"], 1.0)
            self.assertTrue(gs["informative_features_retained_passed"])

    def test_byte_for_byte_determinism_isolated_from_global_random(self) -> None:
        random.seed(123)
        p1 = export_meta_labeling_bet_sizing_for_investing_os(seed=2026)
        random.seed(999999)
        _ = [random.random() for _ in range(50)]
        p2 = export_meta_labeling_bet_sizing_for_investing_os(seed=2026)
        self.assertEqual(
            json.dumps(p1, sort_keys=True),
            json.dumps(p2, sort_keys=True),
        )

    def test_fail_closed_validation(self) -> None:
        # Booleans, NaN, Inf, negative/zero rejected
        with self.assertRaises(ValueError):
            TripleBarrierConfig(profit_take_mult=float("nan"))
        with self.assertRaises(ValueError):
            TripleBarrierConfig(stop_loss_mult=float("inf"))
        with self.assertRaises(ValueError):
            TripleBarrierConfig(vertical_horizon_bars=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            MetaLabelingCostModel(spread_bps=-1.0)
        with self.assertRaises(ValueError):
            compute_calibrated_bet_size(1.5)
        with self.assertRaises(ValueError):
            compute_calibrated_bet_size(float("nan"))
        with self.assertRaises(ValueError):
            compute_calibrated_bet_size(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            estimate_daily_volatility([100.0, -5.0, 101.0])
        with self.assertRaises(ValueError):
            apply_triple_barrier_labeling([100.0, 101.0, 102.0], [0], [0])
        with self.assertRaises(ValueError):
            export_meta_labeling_bet_sizing_for_investing_os(seed=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            export_meta_labeling_bet_sizing_for_investing_os(n_bars=50)

    def test_cli_compact_stdout_and_output_file_roundtrip(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        script = repo_root / "labs" / "meta_labeling_bet_sizing_lab.py"

        proc = subprocess.run(
            [sys.executable, str(script), "--compact", "--seed", "2026"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        stdout_payload = json.loads(proc.stdout)
        self.assertEqual(stdout_payload["schema_version"], SCHEMA_VERSION)
        self.assertTrue(stdout_payload["gate_summary"]["all_gates_passed"])

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "nested" / "meta_export.json"
            subprocess.run(
                [
                    sys.executable,
                    str(script),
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
            file_payload = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(
                json.dumps(stdout_payload, sort_keys=True),
                json.dumps(file_payload, sort_keys=True),
            )


if __name__ == "__main__":
    unittest.main()
