"""Hard-gate unit tests for labs/multi_regime_strategy_factory.py.

Verifies:
1. Deterministic 4-regime generation and Investing OS regime alias mapping.
2. Borrow, spread, slippage, short-exposure, and regime-multiplier cost monotonicity.
3. Genuine Bailey-López de Prado DSR and purged/embargoed walk-forward PBO math.
4. 100% noise control rejection across >=3 distinct noise archetypes and multiple seeds.
5. Regime-conditioned weight conservation (sum == 1.0, zero weight to rejected controls).
6. Investing OS v2 cross-repo JSON contract compatibility and CLI --output determinism.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import unittest

from labs.multi_regime_strategy_factory import (
    MAX_PBO,
    MIN_DEFLATED_SHARPE_PROB,
    MIN_OOS_NET_SHARPE,
    MIN_POSITIVE_FOLD_RATIO,
    MIN_SURVIVING_REGIMES,
    REGIME_DEFINITIONS,
    REGIME_ORDER,
    REGIME_TO_INVESTING_OS_ALIAS,
    SCHEMA_VERSION,
    SOURCE_REPO,
    RegimeCostModel,
    build_multi_regime_timeline,
    compute_deflated_sharpe_probability,
    compute_deflated_sharpe_ratio,
    export_multi_regime_signals_for_investing_os,
    generate_multi_regime_canonical_strategies,
    generate_noise_control_lookback_datamined,
    generate_noise_control_spurious_cycle,
    generate_noise_control_white_noise,
    run_multi_regime_walkforward_evaluation,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestMultiRegimeTimelineAndDefinitions(unittest.TestCase):
    def test_four_regimes_and_investing_os_aliases(self) -> None:
        self.assertEqual(
            REGIME_ORDER,
            ("low_vol_bull", "inflation_rate_shock", "credit_crunch", "chop"),
        )
        self.assertEqual(
            REGIME_TO_INVESTING_OS_ALIAS,
            {
                "low_vol_bull": "expansion",
                "inflation_rate_shock": "late_cycle_tightening",
                "credit_crunch": "credit_stress",
                "chop": "transition_recovery",
            },
        )
        self.assertEqual(REGIME_DEFINITIONS["low_vol_bull"]["cost_multiplier"], 1.0)
        self.assertEqual(REGIME_DEFINITIONS["inflation_rate_shock"]["cost_multiplier"], 1.5)
        self.assertEqual(REGIME_DEFINITIONS["credit_crunch"]["cost_multiplier"], 2.25)
        self.assertEqual(REGIME_DEFINITIONS["chop"]["cost_multiplier"], 1.25)

    def test_timeline_is_balanced_and_deterministic(self) -> None:
        t1 = build_multi_regime_timeline(n_periods=240)
        t2 = build_multi_regime_timeline(n_periods=240)
        self.assertEqual(t1, t2)
        self.assertEqual(len(t1), 240)
        for reg in REGIME_ORDER:
            self.assertEqual(t1.count(reg), 60)

        with self.assertRaises(ValueError):
            build_multi_regime_timeline(n_periods=20)

    def test_export_is_byte_for_byte_deterministic_and_isolated_from_global_rng(self) -> None:
        p1 = export_multi_regime_signals_for_investing_os(seed=2026)
        random.seed(1234567)
        _ = [random.random() for _ in range(100)]
        p2 = export_multi_regime_signals_for_investing_os(seed=2026)
        self.assertEqual(
            json.dumps(p1, sort_keys=True),
            json.dumps(p2, sort_keys=True),
        )

    def test_different_seeds_produce_distinct_series(self) -> None:
        timeline = build_multi_regime_timeline(n_periods=120)
        s1 = generate_multi_regime_canonical_strategies(timeline, seed=2026)
        s2 = generate_multi_regime_canonical_strategies(timeline, seed=2027)
        self.assertNotEqual(s1[0]["variants"], s2[0]["variants"])


class TestRegimeCostModelMonotonicity(unittest.TestCase):
    def test_regime_cost_drag_ordering(self) -> None:
        cm = RegimeCostModel(
            spread_bps=8.0,
            slippage_bps=10.0,
            commission_bps=2.0,
            borrow_bps_annual=60.0,
            short_exposure=0.30,
            turnover_per_period=0.20,
        )
        drags = {reg: cm.cost_drag_per_period(reg) for reg in REGIME_ORDER}
        self.assertGreater(drags["credit_crunch"], drags["inflation_rate_shock"])
        self.assertGreater(drags["inflation_rate_shock"], drags["chop"])
        self.assertGreater(drags["chop"], drags["low_vol_bull"])

    def test_higher_borrow_bps_strictly_lowers_net_return(self) -> None:
        timeline = build_multi_regime_timeline(n_periods=160)
        strat = generate_multi_regime_canonical_strategies(timeline, seed=2026)[0]
        variants = strat["variants"]

        borrow_levels = [0.0, 50.0, 150.0, 400.0]
        net_cagrs: list[float] = []
        net_totals: list[float] = []
        for borrow_bps in borrow_levels:
            cm = RegimeCostModel(
                spread_bps=8.0,
                slippage_bps=10.0,
                commission_bps=2.0,
                borrow_bps_annual=borrow_bps,
                short_exposure=0.35,
                turnover_per_period=0.15,
            )
            ev = run_multi_regime_walkforward_evaluation(variants, timeline, cost_model=cm)
            net_cagrs.append(ev["net_metrics"]["cagr"])
            net_totals.append(ev["net_metrics"]["total_return"])

        for prev, curr in zip(net_cagrs, net_cagrs[1:]):
            self.assertGreater(prev, curr, "Higher borrow_bps_annual must strictly lower net CAGR")
        for prev, curr in zip(net_totals, net_totals[1:]):
            self.assertGreater(prev, curr, "Higher borrow_bps_annual must strictly lower net total return")

    def test_higher_spread_slippage_and_short_exposure_strictly_lower_net_return(self) -> None:
        timeline = build_multi_regime_timeline(n_periods=160)
        variants = generate_multi_regime_canonical_strategies(timeline, seed=2026)[1]["variants"]

        c_low = RegimeCostModel(
            spread_bps=4.0, slippage_bps=5.0, commission_bps=1.0,
            borrow_bps_annual=40.0, short_exposure=0.10, turnover_per_period=0.20,
        )
        c_mid = RegimeCostModel(
            spread_bps=16.0, slippage_bps=20.0, commission_bps=1.0,
            borrow_bps_annual=40.0, short_exposure=0.10, turnover_per_period=0.20,
        )
        c_high = RegimeCostModel(
            spread_bps=16.0, slippage_bps=20.0, commission_bps=1.0,
            borrow_bps_annual=40.0, short_exposure=0.60, turnover_per_period=0.20,
        )

        ev_low = run_multi_regime_walkforward_evaluation(variants, timeline, cost_model=c_low)
        ev_mid = run_multi_regime_walkforward_evaluation(variants, timeline, cost_model=c_mid)
        ev_high = run_multi_regime_walkforward_evaluation(variants, timeline, cost_model=c_high)

        self.assertGreater(ev_low["net_metrics"]["cagr"], ev_mid["net_metrics"]["cagr"])
        self.assertGreater(ev_mid["net_metrics"]["cagr"], ev_high["net_metrics"]["cagr"])

    def test_invalid_cost_model_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RegimeCostModel(borrow_bps_annual=-10.0)
        with self.assertRaises(ValueError):
            RegimeCostModel(short_exposure=-0.1)
        with self.assertRaises(ValueError):
            RegimeCostModel(periods_per_year=0.0)
        with self.assertRaises(ValueError):
            RegimeCostModel().cost_drag_per_period("unknown_regime")


class TestDeflatedSharpeAndPurgedCVMath(unittest.TestCase):
    def test_dsr_multiple_testing_penalty_and_alias(self) -> None:
        self.assertIs(compute_deflated_sharpe_ratio, compute_deflated_sharpe_probability)
        rng = random.Random(42)
        returns = [0.008 + rng.gauss(0.0, 0.03) for _ in range(120)]

        d1 = compute_deflated_sharpe_probability(returns, n_trials=1, periods_per_year=12.0)
        d10 = compute_deflated_sharpe_probability(returns, n_trials=10, periods_per_year=12.0)
        d100 = compute_deflated_sharpe_probability(returns, n_trials=100, periods_per_year=12.0)

        self.assertEqual(d1["sr_benchmark"], 0.0)
        self.assertGreater(d10["sr_benchmark"], d1["sr_benchmark"])
        self.assertGreater(d100["sr_benchmark"], d10["sr_benchmark"])
        self.assertGreaterEqual(d1["deflated_sharpe_prob"], d10["deflated_sharpe_prob"])
        self.assertGreaterEqual(d10["deflated_sharpe_prob"], d100["deflated_sharpe_prob"])

    def test_dsr_penalizes_negative_skew_and_high_kurtosis(self) -> None:
        # Two positive-mean series with identical length: one symmetric, one with a sharp left-tail crash
        symmetric = [0.015, 0.005] * 40
        left_tail = [0.014] * 76 + [-0.04, -0.04, -0.04, -0.04]
        # Rescale left_tail to match symmetric's exact mean and sample std
        m_s = sum(symmetric) / len(symmetric)
        sd_s = math.sqrt(sum((x - m_s) ** 2 for x in symmetric) / (len(symmetric) - 1))
        m_l = sum(left_tail) / len(left_tail)
        sd_l = math.sqrt(sum((x - m_l) ** 2 for x in left_tail) / (len(left_tail) - 1))
        matched_left_tail = [m_s + (x - m_l) * (sd_s / sd_l) for x in left_tail]

        d_sym = compute_deflated_sharpe_probability(symmetric, n_trials=5, periods_per_year=12.0)
        d_crash = compute_deflated_sharpe_probability(matched_left_tail, n_trials=5, periods_per_year=12.0)

        self.assertAlmostEqual(d_sym["sharpe"], d_crash["sharpe"], places=3)
        self.assertGreater(
            d_sym["deflated_sharpe_prob"],
            d_crash["deflated_sharpe_prob"],
            "Negative skew + fat tails must reduce Deflated Sharpe Probability",
        )

    def test_dsr_edge_cases(self) -> None:
        self.assertEqual(
            compute_deflated_sharpe_probability([0.01, 0.02, 0.03]),
            {"sharpe": 0.0, "sr_benchmark": 0.0, "deflated_sharpe_prob": 0.0},
        )
        flat = compute_deflated_sharpe_probability([0.01] * 24, n_trials=5)
        self.assertEqual(flat["sharpe"], 0.0)
        self.assertLessEqual(flat["deflated_sharpe_prob"], 0.5)

    def test_purge_and_embargo_fold_accounting(self) -> None:
        timeline = build_multi_regime_timeline(n_periods=200)
        variants = generate_multi_regime_canonical_strategies(timeline, seed=2026)[0]["variants"]
        ev = run_multi_regime_walkforward_evaluation(
            variants, timeline, cost_model=RegimeCostModel(), n_folds=5, purge_bars=2, embargo_bars=3
        )
        self.assertEqual(ev["n_folds"], 5)
        for fold in ev["folds"]:
            self.assertEqual(
                fold["train_bars"] + fold["test_bars"] + fold["purged_and_embargoed_bars"],
                200,
            )


class TestNoiseControlRejectionAndRegimeSurvival(unittest.TestCase):
    def test_100_percent_noise_rejection_across_all_archetypes(self) -> None:
        payload = export_multi_regime_signals_for_investing_os(seed=2026)
        gate = payload["gate_summary"]

        self.assertGreaterEqual(gate["noise_controls_tested"], 3)
        self.assertEqual(gate["noise_controls_rejected"], gate["noise_controls_tested"])
        self.assertEqual(gate["noise_rejection_rate"], 1.0)
        self.assertTrue(gate["all_promoted_survive_dsr_pbo"])
        self.assertGreaterEqual(gate["exported_strategy_count"], 3)

        noise_entries = [h for h in payload["candidate_hypotheses"] if h["role"] == "overfit_control"]
        archetypes = {h["archetype"] for h in noise_entries}
        self.assertGreaterEqual(len(archetypes), 3)
        for noise in noise_entries:
            self.assertEqual(noise["verdict"], "REJECT_OVERFIT", f"Noise control {noise['name']} was not rejected")
            self.assertGreaterEqual(len(noise["strategy_returns_by_variant"]), 12)
            self.assertTrue(noise["gate_failures"])

        promoted_entries = [
            h for h in payload["candidate_hypotheses"] if h["verdict"] == "PROMOTE_TO_BAYESIAN_ALLOCATOR"
        ]
        self.assertEqual(len(promoted_entries), gate["exported_strategy_count"])
        for prom in promoted_entries:
            ws = prom["walkforward_summary"]
            self.assertGreaterEqual(ws["net_sharpe"], MIN_OOS_NET_SHARPE)
            self.assertGreaterEqual(prom["deflated_sharpe_prob"], MIN_DEFLATED_SHARPE_PROB)
            self.assertLessEqual(ws["pbo"], MAX_PBO)
            self.assertGreaterEqual(ws["positive_fold_ratio"], MIN_POSITIVE_FOLD_RATIO)
            self.assertGreaterEqual(prom["surviving_regimes_count"], MIN_SURVIVING_REGIMES)

    def test_noise_controls_rejected_100_percent_across_multiple_seeds(self) -> None:
        for seed in (2026, 2027, 2028):
            payload = export_multi_regime_signals_for_investing_os(seed=seed)
            self.assertEqual(
                payload["gate_summary"]["noise_rejection_rate"],
                1.0,
                f"Expected 100% noise rejection for seed={seed}",
            )

    def test_individual_noise_generators_produce_distinct_archetypes(self) -> None:
        timeline = build_multi_regime_timeline(n_periods=120)
        w = generate_noise_control_white_noise(timeline, seed=1, n_variants=12)
        s = generate_noise_control_spurious_cycle(timeline, seed=2, n_variants=12)
        d = generate_noise_control_lookback_datamined(timeline, seed=3, n_variants=12)
        self.assertEqual(len(w), 12)
        self.assertEqual(len(s), 12)
        self.assertEqual(len(d), 12)
        self.assertNotEqual(list(w.keys()), list(s.keys()))
        self.assertNotEqual(list(s.keys()), list(d.keys()))


class TestRegimeWeightConservationAndCrossRepoContract(unittest.TestCase):
    def test_regime_weights_sum_to_one_and_exclude_rejected_controls(self) -> None:
        payload = export_multi_regime_signals_for_investing_os(seed=2026)
        rejected_names = {
            h["name"] for h in payload["candidate_hypotheses"] if h["verdict"] != "PROMOTE_TO_BAYESIAN_ALLOCATOR"
        }
        promoted_names = set(payload["gate_summary"]["promoted_strategies"])

        for reg in REGIME_ORDER:
            block = payload["regime_conditioned_signals"][reg]
            weights = block["strategy_weights"]
            self.assertAlmostEqual(sum(weights.values()), 1.0, places=6)
            self.assertAlmostEqual(block["total_weight"], 1.0, places=6)
            self.assertEqual(set(weights.keys()), promoted_names)
            for rej in rejected_names:
                self.assertNotIn(rej, weights)
            for w in weights.values():
                self.assertGreater(w, 0.0)

        for reg, alias in REGIME_TO_INVESTING_OS_ALIAS.items():
            ios_block = payload["investing_os_regime_signals"][alias]
            self.assertEqual(ios_block["source_regime"], reg)
            self.assertAlmostEqual(sum(ios_block["strategy_weights"].values()), 1.0, places=6)
            self.assertEqual(
                ios_block["strategy_weights"],
                payload["regime_conditioned_signals"][reg]["strategy_weights"],
            )

        # Verify weights genuinely vary across regimes (credit_crunch vs low_vol_bull)
        self.assertNotEqual(
            payload["regime_conditioned_signals"]["low_vol_bull"]["strategy_weights"],
            payload["regime_conditioned_signals"]["credit_crunch"]["strategy_weights"],
        )

    def test_investing_os_v2_schema_and_pipeline_contract(self) -> None:
        payload = export_multi_regime_signals_for_investing_os(seed=2026)
        parsed = json.loads(json.dumps(payload))
        self.assertEqual(parsed, payload)
        self.assertEqual(parsed["schema_version"], SCHEMA_VERSION)
        self.assertEqual(parsed["source_repo"], SOURCE_REPO)

        required_pipeline_keys = {
            "name",
            "role",
            "source_repo",
            "strategy_returns_by_variant",
            "n_folds",
            "purge_bars",
            "embargo_bars",
            "periods_per_year",
            "round_trip_cost_bps",
            "turnover_per_period",
            "walkforward_summary",
            "deflated_sharpe_prob",
            "regime_breakdown",
            "verdict",
        }
        for cand in parsed["candidate_hypotheses"]:
            self.assertTrue(required_pipeline_keys.issubset(cand.keys()))
            self.assertEqual(cand["source_repo"], SOURCE_REPO)
            self.assertEqual(set(cand["regime_breakdown"].keys()), set(REGIME_ORDER))
            lengths = {len(s) for s in cand["strategy_returns_by_variant"].values()}
            self.assertEqual(lengths, {240})

    def test_cli_stdout_and_output_file_are_deterministic(self) -> None:
        scratch_dir = Path(__file__).resolve().parent / ".cli_test_scratch"
        scratch_dir.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(scratch_dir, ignore_errors=True))
        out_file = scratch_dir / "multi_regime_signals.json"

        cmd_stdout = [
            sys.executable,
            "-m",
            "labs.multi_regime_strategy_factory",
            "--periods",
            "160",
            "--seed",
            "2026",
            "--compact",
        ]
        res_stdout = subprocess.run(
            cmd_stdout, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True
        )
        cmd_file = cmd_stdout + ["--output", str(out_file)]
        subprocess.run(
            cmd_file, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True
        )

        self.assertTrue(out_file.is_file())
        file_text = out_file.read_text(encoding="utf-8").strip()
        stdout_text = res_stdout.stdout.strip()
        self.assertEqual(file_text, stdout_text)
        parsed = json.loads(file_text)
        self.assertEqual(parsed["schema_version"], SCHEMA_VERSION)
        self.assertEqual(parsed["gate_summary"]["noise_rejection_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
