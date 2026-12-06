"""Unit tests for the Self-Pruning Alpha Ensemble & Decay Detector Lab."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from labs.autonomous_alpha_ensemble_lab import (
    REGIMES,
    SCHEMA_VERSION,
    SOURCE_REPO,
    STATUS_ACTIVE,
    STATUS_RETIRED_ALPHA_DECAY,
    CusumDecayConfig,
    SleeveSpec,
    allocate_regime_ensemble_weights,
    compute_performance_metrics,
    default_sleeve_specs,
    detect_alpha_decay_cusum,
    estimate_causal_regime_probabilities,
    export_ensemble_allocation_manifest,
    project_onto_capped_simplex,
    run_autonomous_alpha_ensemble,
    simulate_multi_regime_sleeves,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
LAB_SCRIPT = REPO_ROOT / "labs" / "autonomous_alpha_ensemble_lab.py"


class TestCausalRegimeEstimator(unittest.TestCase):
    def test_regime_probs_sum_to_one_and_are_strictly_causal(self) -> None:
        sim = simulate_multi_regime_sleeves(seed=2026, n_periods=320)
        mkt_ret = sim["market_returns"]
        mkt_disp = sim["market_dispersion"]

        for t in (0, 3, 25, 100, 200, 319):
            probs = estimate_causal_regime_probabilities(mkt_ret, mkt_disp, t=t)
            self.assertEqual(set(probs.keys()), set(REGIMES))
            self.assertAlmostEqual(sum(probs.values()), 1.0, places=12)
            for p in probs.values():
                self.assertGreaterEqual(p, 0.0)
                self.assertLessEqual(p, 1.0)

        # Strict zero-look-ahead test: perturbing bars >= t must not change probs at t
        t_check = 150
        probs_orig = estimate_causal_regime_probabilities(mkt_ret, mkt_disp, t=t_check)
        perturbed_ret = list(mkt_ret)
        perturbed_disp = list(mkt_disp)
        for k in range(t_check, len(perturbed_ret)):
            perturbed_ret[k] = -0.25 if k % 2 == 0 else 0.25
            perturbed_disp[k] = 5.0
        probs_pert = estimate_causal_regime_probabilities(perturbed_ret, perturbed_disp, t=t_check)
        for reg in REGIMES:
            self.assertEqual(probs_orig[reg], probs_pert[reg])

    def test_regime_filter_identifies_crisis_vs_bull(self) -> None:
        bull_ret = [0.0008 + (0.0002 if i % 2 == 0 else -0.0002) for i in range(40)]
        bull_disp = [0.45 for _ in range(40)]
        p_bull = estimate_causal_regime_probabilities(bull_ret, bull_disp, t=40)
        self.assertEqual(max(p_bull, key=lambda r: p_bull[r]), "bull_trend")

        crisis_ret = [-0.0015 + (0.020 if i % 2 == 0 else -0.020) for i in range(40)]
        crisis_disp = [1.40 for _ in range(40)]
        p_crisis = estimate_causal_regime_probabilities(crisis_ret, crisis_disp, t=40)
        self.assertEqual(max(p_crisis, key=lambda r: p_crisis[r]), "crisis_high_vol")


class TestCusumAlphaDecayDetector(unittest.TestCase):
    def test_detects_structural_alpha_collapse_and_retires_sleeve(self) -> None:
        rng = random.Random(123)
        baseline = [0.0012 + rng.gauss(0.0, 0.005) for _ in range(120)]
        healthy_post = [0.0010 + rng.gauss(0.0, 0.005) for _ in range(30)]
        collapsed = [-0.0035 + rng.gauss(0.0, 0.007) for _ in range(120)]
        series = baseline + healthy_post + collapsed

        res = detect_alpha_decay_cusum(
            series,
            baseline_periods=120,
            sleeve_id="synthetic_broken",
            config=CusumDecayConfig(),
        )
        self.assertTrue(res["decay_detected"])
        self.assertEqual(res["status"], STATUS_RETIRED_ALPHA_DECAY)
        self.assertIsNotNone(res["detected_at_period"])
        self.assertGreaterEqual(res["detected_at_period"], 150)
        self.assertLess(res["detected_at_period"], 210)
        self.assertGreaterEqual(res["cusum_max"], res["threshold_h"])
        # One-sided downward CUSUM and Page-Hinkley max are mathematically equivalent
        self.assertAlmostEqual(res["cusum_max"], res["page_hinkley_max"], places=5)

    def test_healthy_stationary_sleeve_stays_active(self) -> None:
        rng = random.Random(456)
        series = [0.0010 + rng.gauss(0.0, 0.0055) for _ in range(400)]
        res = detect_alpha_decay_cusum(
            series,
            baseline_periods=120,
            sleeve_id="healthy_alpha",
            config=CusumDecayConfig(),
        )
        self.assertFalse(res["decay_detected"])
        self.assertEqual(res["status"], STATUS_ACTIVE)
        self.assertIsNone(res["detected_at_period"])

    def test_cusum_fail_closed_validation(self) -> None:
        with self.assertRaises(ValueError):
            detect_alpha_decay_cusum([], baseline_periods=0)
        with self.assertRaises(ValueError):
            detect_alpha_decay_cusum([0.001] * 80, baseline_periods=20)
        with self.assertRaises(ValueError):
            detect_alpha_decay_cusum([0.001] * 100 + [float("nan")], baseline_periods=60)


class TestRegimeEnsembleAllocator(unittest.TestCase):
    def test_capped_simplex_projection_enforces_sum_caps_and_retirements(self) -> None:
        scores = {"a": 100.0, "b": 10.0, "c": 5.0, "d": 2.0, "decoy": 50.0}
        caps = {"a": 0.40, "b": 0.35, "c": 0.35, "d": 0.30, "decoy": 0.30}
        weights = project_onto_capped_simplex(
            scores,
            caps,
            retired_sleeves={"decoy"},
        )
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=12)
        self.assertEqual(weights["decoy"], 0.0)
        self.assertAlmostEqual(weights["a"], 0.40, places=12)
        for sid, w in weights.items():
            self.assertGreaterEqual(w, 0.0)
            self.assertLessEqual(w, caps[sid] + 1e-12)

    def test_capped_simplex_fail_closed_on_infeasible_caps(self) -> None:
        with self.assertRaises(ValueError):
            project_onto_capped_simplex(
                {"a": 1.0, "b": 1.0},
                {"a": 0.40, "b": 0.40},
            )
        with self.assertRaises(ValueError):
            project_onto_capped_simplex(
                {"a": 1.0},
                {"a": 1.0},
                retired_sleeves={"a"},
            )

    def test_inverse_vol_and_correlation_diversification_tilts(self) -> None:
        sleeve_ids = ["low_vol_orth", "high_vol_corr_1", "high_vol_corr_2"]
        probs = {
            "bull_trend": 1.0,
            "mean_reverting_chop": 0.0,
            "crisis_high_vol": 0.0,
            "recovery_expansion": 0.0,
        }
        edges = {sid: {r: 1.5 for r in REGIMES} for sid in sleeve_ids}
        vols = {"low_vol_orth": 0.005, "high_vol_corr_1": 0.010, "high_vol_corr_2": 0.010}
        corrs = {
            "low_vol_orth": {"low_vol_orth": 1.0, "high_vol_corr_1": 0.0, "high_vol_corr_2": 0.0},
            "high_vol_corr_1": {"low_vol_orth": 0.0, "high_vol_corr_1": 1.0, "high_vol_corr_2": 0.90},
            "high_vol_corr_2": {"low_vol_orth": 0.0, "high_vol_corr_1": 0.90, "high_vol_corr_2": 1.0},
        }
        caps = {sid: 0.70 for sid in sleeve_ids}
        w = allocate_regime_ensemble_weights(
            sleeve_ids=sleeve_ids,
            regime_probs=probs,
            regime_edge_scores=edges,
            volatilities=vols,
            corr_matrix=corrs,
            capacity_caps=caps,
        )
        self.assertAlmostEqual(sum(w.values()), 1.0, places=12)
        self.assertGreater(w["low_vol_orth"], w["high_vol_corr_1"])
        self.assertAlmostEqual(w["high_vol_corr_1"], w["high_vol_corr_2"], places=12)

    def test_regime_conditioning_tilts_toward_specialist_sleeve(self) -> None:
        sleeve_ids = ["mom", "stat_arb"]
        edges = {
            "mom": {"bull_trend": 3.0, "mean_reverting_chop": 0.1, "crisis_high_vol": 0.1, "recovery_expansion": 1.0},
            "stat_arb": {"bull_trend": 0.2, "mean_reverting_chop": 3.0, "crisis_high_vol": 2.0, "recovery_expansion": 0.5},
        }
        vols = {"mom": 0.006, "stat_arb": 0.006}
        corrs = {"mom": {"mom": 1.0, "stat_arb": 0.0}, "stat_arb": {"mom": 0.0, "stat_arb": 1.0}}
        caps = {"mom": 0.85, "stat_arb": 0.85}

        w_bull = allocate_regime_ensemble_weights(
            sleeve_ids=sleeve_ids,
            regime_probs={"bull_trend": 1.0, "mean_reverting_chop": 0.0, "crisis_high_vol": 0.0, "recovery_expansion": 0.0},
            regime_edge_scores=edges,
            volatilities=vols,
            corr_matrix=corrs,
            capacity_caps=caps,
        )
        w_chop = allocate_regime_ensemble_weights(
            sleeve_ids=sleeve_ids,
            regime_probs={"bull_trend": 0.0, "mean_reverting_chop": 1.0, "crisis_high_vol": 0.0, "recovery_expansion": 0.0},
            regime_edge_scores=edges,
            volatilities=vols,
            corr_matrix=corrs,
            capacity_caps=caps,
        )
        self.assertGreater(w_bull["mom"], w_bull["stat_arb"])
        self.assertGreater(w_chop["stat_arb"], w_chop["mom"])


class TestAutonomousAlphaEnsembleEndToEnd(unittest.TestCase):
    def test_default_manifest_passes_all_gates_and_retires_decoy(self) -> None:
        manifest = export_ensemble_allocation_manifest(seed=2026)

        self.assertEqual(manifest["schema_version"], SCHEMA_VERSION)
        self.assertEqual(manifest["source_repo"], SOURCE_REPO)
        self.assertIn("target_entrypoint", manifest)

        gs = manifest["gate_summary"]
        self.assertTrue(gs["weights_sum_to_one_passed"])
        self.assertLess(gs["max_weight_sum_error"], 1e-9)
        self.assertTrue(gs["capacity_caps_respected_passed"])
        self.assertTrue(gs["retired_sleeves_zero_weight_passed"])
        self.assertTrue(gs["decoy_100pct_retired_passed"])
        self.assertTrue(gs["zero_false_retirements_passed"])
        self.assertTrue(gs["ensemble_beats_all_single_sleeves_passed"])
        self.assertTrue(gs["ensemble_beats_unpruned_ew_passed"])
        self.assertTrue(gs["cost_accounting_conserved_passed"])
        self.assertTrue(gs["all_gates_passed"])

        # Canonical sleeve roster verification
        sleeve_ids = {s["sleeve_id"] for s in manifest["sleeves"]}
        expected_ids = {
            "walk_forward_momentum",
            "multi_regime_trend_value",
            "stat_arb_cointegration",
            "meta_labeled_quality",
            "decaying_overfit_decoy",
        }
        self.assertEqual(sleeve_ids, expected_ids)

        # Decoy is strictly retired with weight 0.0
        self.assertEqual(manifest["retired_sleeves"], ["decaying_overfit_decoy"])
        self.assertEqual(manifest["allocations"]["decaying_overfit_decoy"], 0.0)
        decoy_entry = next(s for s in manifest["sleeves"] if s["sleeve_id"] == "decaying_overfit_decoy")
        self.assertEqual(decoy_entry["status"], STATUS_RETIRED_ALPHA_DECAY)
        self.assertEqual(decoy_entry["target_weight"], 0.0)
        self.assertTrue(decoy_entry["decay_detection"]["decay_detected"])

        # Serialized allocations sum to 1.0 within < 1e-9 and obey capacity caps
        allocs = manifest["allocations"]
        self.assertLess(abs(sum(allocs.values()) - 1.0), 1e-9)
        for s in manifest["sleeves"]:
            self.assertLessEqual(allocs[s["sleeve_id"]], s["capacity_cap"] + 1e-12)

        # Out-of-sample Sharpe outperformance
        bc = manifest["benchmark_comparison"]
        self.assertGreater(bc["ensemble_net_sharpe"], bc["best_single_sleeve_net_sharpe"])
        self.assertGreater(bc["ensemble_net_sharpe"], bc["unpruned_equal_weight_net_sharpe"])
        self.assertGreater(bc["sharpe_outperformance_vs_best_single"], 0.0)

    def test_reproducibility_and_multi_seed_robustness(self) -> None:
        m1 = export_ensemble_allocation_manifest(seed=2026)
        m2 = export_ensemble_allocation_manifest(seed=2026)
        self.assertEqual(json.dumps(m1, sort_keys=True), json.dumps(m2, sort_keys=True))

        for seed in (2024, 2025, 2026, 42, 7, 101, 999):
            m = run_autonomous_alpha_ensemble(seed=seed)
            self.assertTrue(m["gate_summary"]["all_gates_passed"], f"Failed gates for seed={seed}")
            self.assertEqual(m["retired_sleeves"], ["decaying_overfit_decoy"])
            self.assertLess(abs(sum(m["allocations"].values()) - 1.0), 1e-9)

    def test_cli_compact_and_output_file(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(LAB_SCRIPT), "--seed", "2026", "--compact"],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = proc.stdout.strip().splitlines()
        self.assertEqual(len(lines), 1, "--compact must emit single-line JSON")
        payload = json.loads(lines[0])
        self.assertEqual(payload["schema_version"], "ensemble_allocation_manifest.v1")
        self.assertTrue(payload["gate_summary"]["all_gates_passed"])

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "ensemble_manifest.json"
            subprocess.run(
                [
                    sys.executable,
                    str(LAB_SCRIPT),
                    "--seed",
                    "2026",
                    "--compact",
                    "--output",
                    str(out_file),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            disk_payload = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(disk_payload["schema_version"], "ensemble_allocation_manifest.v1")
            self.assertEqual(disk_payload["retired_sleeves"], ["decaying_overfit_decoy"])


if __name__ == "__main__":
    unittest.main()
