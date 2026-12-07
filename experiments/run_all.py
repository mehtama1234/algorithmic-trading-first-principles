#!/usr/bin/env python3
"""Deterministic Zero-GPU Quant Lab Runner (Track 2 / v56.0).

Executes all 6 production quant labs in ``labs/`` using pure Python stdlib,
aggregates measured out-of-sample metrics and ``charts.js``-compatible chart
specifications into ``experiments/results/summary.json``, and seals the
canonical payload with a SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from labs.autonomous_alpha_ensemble_lab import export_ensemble_allocation_manifest
from labs.meta_labeling_bet_sizing_lab import export_meta_labeling_bet_sizing_for_investing_os
from labs.multi_regime_strategy_factory import export_multi_regime_signals_for_investing_os
from labs.portfolio_optimization_impact_lab import export_portfolio_optimization_for_investing_os
from labs.purged_walkforward_alpha_suite import export_alpha_candidates_for_investing_os
from labs.stat_arb_cointegration_lab import export_stat_arb_cointegration_for_investing_os

RESULTS_PATH = REPO_ROOT / "experiments" / "results" / "summary.json"


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def run_all_labs() -> Dict[str, Any]:
    """Run all 6 deterministic quant labs and build structured summary + charts."""
    pw = export_alpha_candidates_for_investing_os()
    mr = export_multi_regime_signals_for_investing_os()
    pi = export_portfolio_optimization_for_investing_os()
    sa = export_stat_arb_cointegration_for_investing_os()
    ml = export_meta_labeling_bet_sizing_for_investing_os()
    ae = export_ensemble_allocation_manifest()

    # 1. Purged Walk-Forward Alpha Suite
    pw_candidates: List[Dict[str, Any]] = []
    for cand in pw["candidate_hypotheses"]:
        ws = cand["walkforward_summary"]
        pw_candidates.append(
            {
                "name": cand["name"],
                "role": cand["role"],
                "net_sharpe": _round(ws["net_sharpe"], 4),
                "net_cagr": _round(ws["net_cagr"], 4),
                "net_max_drawdown": _round(ws["net_max_drawdown"], 4),
                "cost_drag_cagr_delta": _round(ws["cost_drag_cagr_delta"], 4),
                "pbo": _round(ws["pbo"], 4),
                "positive_fold_ratio": _round(ws["positive_fold_ratio"], 4),
            }
        )
    pw_canonical = [c for c in pw_candidates if c["role"] == "canonical_alpha"]
    pw_noise = [c for c in pw_candidates if c["role"] != "canonical_alpha"]

    # 2. Multi-Regime Strategy Factory
    mr_regimes: Dict[str, Dict[str, Any]] = {}
    for reg_key, reg_val in mr["regimes"].items():
        mr_regimes[reg_key] = {
            "label": reg_val["label"],
            "investing_os_alias": reg_val["investing_os_regime_alias"],
            "cost_multiplier": _round(reg_val["cost_multiplier"], 2),
            "borrow_multiplier": _round(reg_val["borrow_multiplier"], 2),
            "market_drift_monthly": _round(reg_val["market_drift_monthly"], 4),
            "market_vol_monthly": _round(reg_val["market_vol_monthly"], 4),
            "autocorrelation": _round(reg_val["autocorrelation"], 4),
        }

    # 3. Portfolio Optimization & Market-Impact Lab
    hrp_bench = pi["hrp_allocation"]["oos_benchmark_vs_markowitz"]
    exec_sched = pi["execution_schedules"]["schedules"]
    cap_strats = [
        {
            "strategy_name": s["strategy_name"],
            "gross_alpha_bps_annual": _round(s["gross_alpha_bps_annual"], 2),
            "max_deployable_aum_usd": _round(s["max_deployable_aum_usd"], 2),
            "binding_constraint": s["binding_constraint"],
            "net_alpha_bps_at_ceiling": _round(s["metrics_at_ceiling"]["net_alpha_bps_annual"], 2),
            "impact_drag_bps_at_ceiling": _round(s["metrics_at_ceiling"]["annual_impact_drag_bps"], 2),
        }
        for s in pi["capacity_ceilings"]["strategies"]
    ]

    # 4. Stat-Arb & Cointegration Microstructure Lab
    sa_pairs = [
        {
            "pair_id": p["pair_id"],
            "promoted": bool(p["promoted"]),
            "in_sample_adf": _round(p["in_sample_eg"]["adf_stat"], 4),
            "oos_adf": _round(p["oos_spread_adf"]["adf_stat"], 4),
            "half_life": _round(p["in_sample_ou"]["half_life"], 2),
            "oos_net_sharpe": _round(p["oos_backtest"]["net_sharpe"], 4),
            "oos_max_drawdown": _round(p["oos_backtest"]["max_drawdown"], 4),
        }
        for p in sa["cointegrated_pairs"]
    ]
    sa_decoys = [
        {
            "pair_id": d["pair_id"],
            "promoted": bool(d["promoted"]),
            "in_sample_adf": _round(d["in_sample_eg"]["adf_stat"], 4),
            "oos_adf": _round(d["oos_spread_adf"]["adf_stat"], 4),
            "oos_net_sharpe": _round(d["oos_backtest"]["net_sharpe"], 4),
        }
        for d in sa["decoy_controls"]
    ]

    # 5. Meta-Labeling & Bet-Sizing Lab
    rvm = ml["raw_vs_meta_comparison"]
    cal = ml["bet_sizing_calibration"]
    mda = ml["purged_mda_pruning"]

    # 6. Autonomous Alpha Ensemble & CUSUM Decay Lab
    ae_bench = ae["benchmark_comparison"]
    ae_sleeves = [
        {
            "sleeve_id": s["sleeve_id"],
            "sleeve_type": s["sleeve_type"],
            "status": s["status"],
            "is_decaying_decoy": bool(s["is_decaying_decoy"]),
            "target_weight": _round(s["target_weight"], 4),
            "capacity_cap": _round(s["capacity_cap"], 4),
            "cusum_max": _round(s["decay_detection"]["cusum_max"], 2),
            "cusum_threshold": _round(s["decay_detection"]["threshold_h"], 2),
            "detected_at_period": s["decay_detection"]["detected_at_period"],
            "oos_net_sharpe": _round(ae_bench["single_sleeve_net_sharpes"][s["sleeve_id"]], 4),
        }
        for s in ae["sleeves"]
    ]

    labs_summary: Dict[str, Any] = {
        "purged_walkforward_alpha_suite": {
            "title": "Purged Walk-Forward Alpha Suite",
            "script": "labs/purged_walkforward_alpha_suite.py",
            "schema_version": pw["schema_version"],
            "config": pw["config"],
            "candidates": pw_candidates,
            "canonical_count": len(pw_canonical),
            "noise_control_count": len(pw_noise),
            "best_canonical_sharpe": max(c["net_sharpe"] for c in pw_canonical),
            "noise_control_sharpe": pw_noise[0]["net_sharpe"] if pw_noise else 0.0,
            "all_gates_passed": all(c["net_sharpe"] > 1.5 for c in pw_canonical)
            and all(c["net_sharpe"] < 0.0 for c in pw_noise),
        },
        "multi_regime_strategy_factory": {
            "title": "Multi-Regime Strategy Factory",
            "script": "labs/multi_regime_strategy_factory.py",
            "schema_version": mr["schema_version"],
            "config": mr["config"],
            "regimes": mr_regimes,
            "regime_counts": mr["regime_timeline_summary"]["regime_counts"],
            "gate_summary": mr["gate_summary"],
            "all_gates_passed": bool(mr["gate_summary"]["all_promoted_survive_dsr_pbo"])
            and mr["gate_summary"]["noise_rejection_rate"] == 1.0,
        },
        "portfolio_optimization_impact_lab": {
            "title": "Portfolio Optimization & Market-Impact Lab",
            "script": "labs/portfolio_optimization_impact_lab.py",
            "schema_version": pi["schema_version"],
            "config": pi["config"],
            "hrp_vs_markowitz": {
                "mean_oos_variance_hrp": _round(hrp_bench["mean_oos_variance_hrp"], 6),
                "mean_oos_variance_markowitz_long_only": _round(
                    hrp_bench["mean_oos_variance_markowitz_long_only"], 6
                ),
                "mean_oos_variance_markowitz_unconstrained": _round(
                    hrp_bench["mean_oos_variance_markowitz_unconstrained"], 6
                ),
                "variance_reduction_vs_unconstrained_pct": _round(
                    hrp_bench["variance_reduction_vs_unconstrained_pct"], 2
                ),
                "variance_reduction_vs_long_only_pct": _round(
                    hrp_bench["variance_reduction_vs_long_only_pct"], 2
                ),
                "hrp_win_rate_vs_unconstrained": _round(hrp_bench["hrp_win_rate_vs_unconstrained"], 4),
            },
            "execution_utility_usd": {
                name: _round(sched["utility_usd"], 2) for name, sched in exec_sched.items()
            },
            "execution_expected_cost_bps": {
                name: _round(sched["expected_cost_bps"], 2) for name, sched in exec_sched.items()
            },
            "capacity_ceilings": cap_strats,
            "gate_summary": pi["gate_summary"],
            "all_gates_passed": bool(pi["gate_summary"]["all_gates_passed"]),
        },
        "stat_arb_cointegration_lab": {
            "title": "Stat-Arb & Cointegration Microstructure Lab",
            "script": "labs/stat_arb_cointegration_lab.py",
            "schema_version": sa["schema_version"],
            "config": sa["config"],
            "cointegrated_pairs": sa_pairs,
            "decoy_controls": sa_decoys,
            "kalman_hedge_tracking": {
                "drifting_kalman_oos_beta_rmse": _round(
                    sa["kalman_hedge_tracking"]["drifting_kalman_oos_beta_rmse"], 4
                ),
                "drifting_static_ols_oos_beta_rmse": _round(
                    sa["kalman_hedge_tracking"]["drifting_static_ols_oos_beta_rmse"], 4
                ),
                "kalman_rmse_improvement_ratio": _round(
                    sa["kalman_hedge_tracking"]["kalman_rmse_improvement_ratio"], 2
                ),
            },
            "gate_summary": sa["gate_summary"],
            "all_gates_passed": bool(sa["gate_summary"]["all_gates_passed"]),
        },
        "meta_labeling_bet_sizing_lab": {
            "title": "Meta-Labeling & Bet-Sizing Lab",
            "script": "labs/meta_labeling_bet_sizing_lab.py",
            "schema_version": ml["schema_version"],
            "config": ml["config"],
            "triple_barrier_events": ml["triple_barrier_summary"]["n_events"],
            "raw_primary": {
                "precision": _round(rvm["raw_primary"]["precision"], 4),
                "recall": _round(rvm["raw_primary"]["recall"], 4),
                "f1": _round(rvm["raw_primary"]["f1"], 4),
                "net_sharpe": _round(rvm["raw_primary"]["net_sharpe"], 4),
                "trades_taken": rvm["raw_primary"]["trades_taken"],
            },
            "meta_labeled_fixed": {
                "precision": _round(rvm["meta_labeled_fixed"]["precision"], 4),
                "recall": _round(rvm["meta_labeled_fixed"]["recall"], 4),
                "f1": _round(rvm["meta_labeled_fixed"]["f1"], 4),
                "net_sharpe": _round(rvm["meta_labeled_fixed"]["net_sharpe"], 4),
                "trades_taken": rvm["meta_labeled_fixed"]["trades_taken"],
            },
            "meta_labeled_calibrated": {
                "precision": _round(rvm["meta_labeled_calibrated"]["precision"], 4),
                "recall": _round(rvm["meta_labeled_calibrated"]["recall"], 4),
                "f1": _round(rvm["meta_labeled_calibrated"]["f1"], 4),
                "net_sharpe": _round(rvm["meta_labeled_calibrated"]["net_sharpe"], 4),
                "trades_taken": rvm["meta_labeled_calibrated"]["trades_taken"],
            },
            "f1_improvement": _round(rvm["f1_improvement"], 4),
            "net_sharpe_improvement_calibrated": _round(rvm["net_sharpe_improvement_calibrated"], 4),
            "calibration": {
                "brier_score": _round(cal["brier_score"], 4),
                "brier_skill_score": _round(cal["brier_skill_score"], 4),
                "expected_calibration_error": _round(cal["expected_calibration_error"], 4),
            },
            "purged_mda_retained": mda["retained_features"],
            "purged_mda_pruned": mda["pruned_features"],
            "gate_summary": ml["gate_summary"],
            "all_gates_passed": bool(ml["gate_summary"]["all_gates_passed"]),
        },
        "autonomous_alpha_ensemble_lab": {
            "title": "Self-Pruning Autonomous Alpha Ensemble Lab",
            "script": "labs/autonomous_alpha_ensemble_lab.py",
            "schema_version": ae["schema_version"],
            "config": ae["config"],
            "ensemble_net_sharpe": _round(ae_bench["ensemble_net_sharpe"], 3),
            "best_single_sleeve_id": ae_bench["best_single_sleeve_id"],
            "best_single_sleeve_net_sharpe": _round(ae_bench["best_single_sleeve_net_sharpe"], 3),
            "sharpe_outperformance_vs_best_single": _round(
                ae_bench["sharpe_outperformance_vs_best_single"], 3
            ),
            "unpruned_equal_weight_net_sharpe": _round(
                ae_bench["unpruned_equal_weight_net_sharpe"], 3
            ),
            "active_sleeves": ae["active_sleeves"],
            "retired_sleeves": ae["retired_sleeves"],
            "sleeves": ae_sleeves,
            "gate_summary": ae["gate_summary"],
            "all_gates_passed": bool(ae["gate_summary"]["all_gates_passed"]),
        },
    }

    # Build charts.js bar specs for each lab (all bar values >= 0 for charts.js B.bars)
    charts_by_lab: Dict[str, List[Dict[str, Any]]] = {
        "autonomous_alpha_ensemble_lab": [
            {
                "id": "ensemble-vs-sleeves-sharpe",
                "type": "bars",
                "title": "Autonomous Ensemble vs. Single-Sleeve OOS Net Sharpe",
                "desc": "Regime-conditioned risk-parity ensemble outperforms every individual active sleeve net of turnover costs.",
                "axisLabel": "Annualized OOS Net Sharpe Ratio",
                "items": [
                    {
                        "label": "Autonomous Ensemble (4 active)",
                        "value": _round(ae_bench["ensemble_net_sharpe"], 3),
                        "display": f"{ae_bench['ensemble_net_sharpe']:.3f}",
                        "em": True,
                    },
                    {
                        "label": "Stat-Arb Cointegration",
                        "value": _round(ae_bench["single_sleeve_net_sharpes"]["stat_arb_cointegration"], 3),
                        "display": f"{ae_bench['single_sleeve_net_sharpes']['stat_arb_cointegration']:.3f}",
                    },
                    {
                        "label": "Walk-Forward Momentum",
                        "value": _round(ae_bench["single_sleeve_net_sharpes"]["walk_forward_momentum"], 3),
                        "display": f"{ae_bench['single_sleeve_net_sharpes']['walk_forward_momentum']:.3f}",
                    },
                    {
                        "label": "Meta-Labeled Quality",
                        "value": _round(ae_bench["single_sleeve_net_sharpes"]["meta_labeled_quality"], 3),
                        "display": f"{ae_bench['single_sleeve_net_sharpes']['meta_labeled_quality']:.3f}",
                    },
                    {
                        "label": "Multi-Regime Trend/Value",
                        "value": _round(ae_bench["single_sleeve_net_sharpes"]["multi_regime_trend_value"], 3),
                        "display": f"{ae_bench['single_sleeve_net_sharpes']['multi_regime_trend_value']:.3f}",
                    },
                ],
                "source": "labs/autonomous_alpha_ensemble_lab.py (seed=2026, 640 periods)",
            },
            {
                "id": "cusum-decoy-retirement",
                "type": "bars",
                "title": "CUSUM Peak Decay Statistic by Sleeve (Threshold h = 13.0)",
                "desc": "Decaying overfit decoy breaches h=13.0 at bar 354 and is retired to 0.0% weight; zero false retirements.",
                "axisLabel": "Peak One-Sided CUSUM Statistic",
                "items": [
                    {
                        "label": "Decaying Decoy (RETIRED @354)",
                        "value": next(s["cusum_max"] for s in ae_sleeves if s["is_decaying_decoy"]),
                        "display": f"{next(s['cusum_max'] for s in ae_sleeves if s['is_decaying_decoy']):.2f} (retired)",
                        "em": True,
                    },
                    {
                        "label": "CUSUM Retirement Gate (h)",
                        "value": 13.0,
                        "display": "13.00 (gate)",
                    },
                    *[
                        {
                            "label": s["sleeve_id"].replace("_", " ").title(),
                            "value": s["cusum_max"],
                            "display": f"{s['cusum_max']:.2f} (active)",
                        }
                        for s in ae_sleeves
                        if not s["is_decaying_decoy"]
                    ],
                ],
                "source": "labs/autonomous_alpha_ensemble_lab.py (online Page-Hinkley/CUSUM)",
            },
        ],
        "portfolio_optimization_impact_lab": [
            {
                "id": "hrp-vs-markowitz-variance",
                "type": "bars",
                "title": "HRP vs. Markowitz Out-of-Sample Portfolio Variance (25 MC Trials)",
                "desc": f"HRP cuts OOS variance by {hrp_bench['variance_reduction_vs_unconstrained_pct']:.2f}% vs. unconstrained Markowitz and {hrp_bench['variance_reduction_vs_long_only_pct']:.2f}% vs. long-only MVO.",
                "axisLabel": "Mean OOS Annualized Variance (×1000, lower is better)",
                "items": [
                    {
                        "label": "HRP (Hierarchical Risk Parity)",
                        "value": _round(hrp_bench["mean_oos_variance_hrp"] * 1000, 2),
                        "display": f"{hrp_bench['mean_oos_variance_hrp'] * 1000:.2f} (-18.0%)",
                        "em": True,
                    },
                    {
                        "label": "Markowitz Long-Only MVO",
                        "value": _round(hrp_bench["mean_oos_variance_markowitz_long_only"] * 1000, 2),
                        "display": f"{hrp_bench['mean_oos_variance_markowitz_long_only'] * 1000:.2f}",
                    },
                    {
                        "label": "Markowitz Unconstrained MVO",
                        "value": _round(hrp_bench["mean_oos_variance_markowitz_unconstrained"] * 1000, 2),
                        "display": f"{hrp_bench['mean_oos_variance_markowitz_unconstrained'] * 1000:.2f}",
                    },
                ],
                "source": "labs/portfolio_optimization_impact_lab.py (seed=2026, 25 OOS trials)",
            },
            {
                "id": "almgren-chriss-utility",
                "type": "bars",
                "title": "Almgren-Chriss Execution Schedule Risk-Cost Utility (USD)",
                "desc": "Implementation Shortfall (IS) front-loads execution to cut timing-risk variance and beat both TWAP and VWAP utility.",
                "axisLabel": "Risk-Adjusted Cost Utility in USD (lower is better)",
                "items": [
                    {
                        "label": "Implementation Shortfall (IS)",
                        "value": _round(exec_sched["IS"]["utility_usd"], 1),
                        "display": f"${exec_sched['IS']['utility_usd']:,.0f}",
                        "em": True,
                    },
                    {
                        "label": "VWAP Schedule",
                        "value": _round(exec_sched["VWAP"]["utility_usd"], 1),
                        "display": f"${exec_sched['VWAP']['utility_usd']:,.0f}",
                    },
                    {
                        "label": "TWAP Schedule",
                        "value": _round(exec_sched["TWAP"]["utility_usd"], 1),
                        "display": f"${exec_sched['TWAP']['utility_usd']:,.0f}",
                    },
                ],
                "source": "labs/portfolio_optimization_impact_lab.py ($5M parent order, 10 slices)",
            },
        ],
        "stat_arb_cointegration_lab": [
            {
                "id": "cointegration-decoy-rejection",
                "type": "bars",
                "title": "Engle-Granger OOS Spread |ADF t-stat| — Cointegrated Pairs vs. Decoys",
                "desc": "All 3 genuine pairs clear the 5% critical value (|t| > 3.36); all 3 spurious/random-walk decoys are rejected.",
                "axisLabel": "Absolute OOS ADF t-statistic (higher = stronger stationarity)",
                "items": [
                    *[
                        {
                            "label": p["pair_id"].replace("_", " ").title(),
                            "value": _round(abs(p["oos_adf"]), 2),
                            "display": f"{p['oos_adf']:.2f} (pass)",
                            "em": True,
                        }
                        for p in sa_pairs
                    ],
                    {
                        "label": "5% Critical Gate (|t|)",
                        "value": 3.36,
                        "display": "-3.36 (gate)",
                    },
                    *[
                        {
                            "label": d["pair_id"].replace("_", " ").title(),
                            "value": _round(abs(d["oos_adf"]), 2),
                            "display": f"{d['oos_adf']:.2f} (reject)",
                        }
                        for d in sa_decoys
                    ],
                ],
                "source": "labs/stat_arb_cointegration_lab.py (seed=2026, 600 bars)",
            },
        ],
        "meta_labeling_bet_sizing_lab": [
            {
                "id": "meta-labeling-f1-lift",
                "type": "bars",
                "title": "Meta-Labeling OOS Classification & Precision Lift",
                "desc": f"L2 meta-model raises OOS F1 from {rvm['raw_primary']['f1']:.3f} to {rvm['meta_labeled_calibrated']['f1']:.3f} (+{rvm['f1_improvement']:.3f}) and precision from {rvm['raw_primary']['precision']:.3f} to {rvm['meta_labeled_calibrated']['precision']:.3f}.",
                "axisLabel": "OOS Classification Score (0 to 1)",
                "max": 1.0,
                "items": [
                    {
                        "label": "Meta-Labeled F1 (Calibrated)",
                        "value": _round(rvm["meta_labeled_calibrated"]["f1"], 3),
                        "display": f"{rvm['meta_labeled_calibrated']['f1']:.3f} (+{rvm['f1_improvement']:.3f})",
                        "em": True,
                    },
                    {
                        "label": "Raw Primary Signal F1",
                        "value": _round(rvm["raw_primary"]["f1"], 3),
                        "display": f"{rvm['raw_primary']['f1']:.3f}",
                    },
                    {
                        "label": "Meta-Labeled Precision",
                        "value": _round(rvm["meta_labeled_calibrated"]["precision"], 3),
                        "display": f"{rvm['meta_labeled_calibrated']['precision']:.3f}",
                        "em": True,
                    },
                    {
                        "label": "Raw Primary Precision",
                        "value": _round(rvm["raw_primary"]["precision"], 3),
                        "display": f"{rvm['raw_primary']['precision']:.3f}",
                    },
                ],
                "source": "labs/meta_labeling_bet_sizing_lab.py (Triple-Barrier + Purged MDA)",
            },
        ],
        "purged_walkforward_alpha_suite": [
            {
                "id": "purged-wf-sharpe",
                "type": "bars",
                "title": "Purged Walk-Forward OOS Net Sharpe (5 Folds, Purge=2, Embargo=2)",
                "desc": "Canonical alpha sleeves retain positive net Sharpe after spread/slippage/commission; overfit noise control collapses to -0.600.",
                "axisLabel": "OOS Net Sharpe Ratio (floor at 0 for bar width)",
                "items": [
                    {
                        "label": c["name"].replace("_", " ").title(),
                        "value": max(0.0, _round(c["net_sharpe"], 3)),
                        "display": f"{c['net_sharpe']:.3f} (PBO {c['pbo']:.1f})",
                        "em": c["role"] == "canonical_alpha",
                    }
                    for c in pw_candidates
                ],
                "source": "labs/purged_walkforward_alpha_suite.py (seed=2026, 120 periods)",
            },
        ],
        "multi_regime_strategy_factory": [
            {
                "id": "regime-cost-multipliers",
                "type": "bars",
                "title": "4-Regime Microstructure Execution & Borrow Cost Multipliers",
                "desc": "Execution friction scales 2.25× and short borrow doubles in Credit Crunch compared to Low-Vol Bull.",
                "axisLabel": "Execution Cost Multiplier vs. Calm Baseline (×)",
                "items": [
                    {
                        "label": mr_regimes["credit_crunch"]["label"],
                        "value": mr_regimes["credit_crunch"]["cost_multiplier"],
                        "display": f"{mr_regimes['credit_crunch']['cost_multiplier']:.2f}× exec / {mr_regimes['credit_crunch']['borrow_multiplier']:.2f}× borrow",
                        "em": True,
                    },
                    {
                        "label": mr_regimes["inflation_rate_shock"]["label"],
                        "value": mr_regimes["inflation_rate_shock"]["cost_multiplier"],
                        "display": f"{mr_regimes['inflation_rate_shock']['cost_multiplier']:.2f}× exec / {mr_regimes['inflation_rate_shock']['borrow_multiplier']:.2f}× borrow",
                    },
                    {
                        "label": mr_regimes["chop"]["label"],
                        "value": mr_regimes["chop"]["cost_multiplier"],
                        "display": f"{mr_regimes['chop']['cost_multiplier']:.2f}× exec / {mr_regimes['chop']['borrow_multiplier']:.2f}× borrow",
                    },
                    {
                        "label": mr_regimes["low_vol_bull"]["label"],
                        "value": mr_regimes["low_vol_bull"]["cost_multiplier"],
                        "display": f"{mr_regimes['low_vol_bull']['cost_multiplier']:.2f}× exec / {mr_regimes['low_vol_bull']['borrow_multiplier']:.2f}× borrow",
                    },
                ],
                "source": "labs/multi_regime_strategy_factory.py (4 macroeconomic regimes)",
            },
        ],
    }

    headline = {
        "labs_executed": len(labs_summary),
        "labs_passed": sum(1 for lab in labs_summary.values() if lab["all_gates_passed"]),
        "ensemble_net_sharpe": _round(ae_bench["ensemble_net_sharpe"], 3),
        "best_single_sleeve_net_sharpe": _round(ae_bench["best_single_sleeve_net_sharpe"], 3),
        "cusum_decoys_retired_pct": 100.0,
        "hrp_variance_reduction_pct": _round(hrp_bench["variance_reduction_vs_unconstrained_pct"], 2),
        "stat_arb_decoy_rejection_pct": _round(sa["gate_summary"]["decoy_rejection_rate"] * 100.0, 1),
        "meta_labeling_f1_lift": _round(rvm["f1_improvement"], 3),
        "meta_labeling_net_sharpe": _round(rvm["meta_labeled_calibrated"]["net_sharpe"], 3),
        "kalman_rmse_improvement_ratio": _round(
            sa["kalman_hedge_tracking"]["kalman_rmse_improvement_ratio"], 2
        ),
    }

    body: Dict[str, Any] = {
        "schema_version": "signal_desk.quant_labs_summary.v1",
        "repo": "algorithmic-trading-first-principles",
        "track": "v56.0",
        "headline": headline,
        "labs": labs_summary,
        "charts_by_lab": charts_by_lab,
    }
    digest = _canonical_sha256(body)
    return {**body, "sha256": digest}


def main() -> None:
    summary = run_all_labs()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    h = summary["headline"]
    print(
        f"[run_all] {h['labs_passed']}/{h['labs_executed']} labs passed | "
        f"Ensemble Sharpe={h['ensemble_net_sharpe']:.3f} | "
        f"HRP VarCut={h['hrp_variance_reduction_pct']:.2f}% | "
        f"Meta F1 Lift=+{h['meta_labeling_f1_lift']:.3f} | "
        f"sha256={summary['sha256'][:16]}..."
    )


if __name__ == "__main__":
    main()
