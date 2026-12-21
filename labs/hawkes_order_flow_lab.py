"""Hawkes Self-Exciting Order-Flow Clustering & Branching-Ratio Stability Lab (v168 wave).

Implements stationary exponential Hawkes process analytics in pure Python stdlib:
    n = alpha / beta < 1                       (branching ratio / sub-criticality)
    E[lambda] == mu / (1 - n)                  (exact stationary intensity conservation)
    Endogenous_Share == (E[lambda] - mu) / E[lambda] == n  (exact endogenous flow identity)
Verifies exact conservation (< 1e-12) and strict clustering-variance monotonicity in branching ratio n.
"""

from __future__ import annotations

from typing import Any


def compute_hawkes_stationarity(
    baseline_mu: float = 2.0,
    alpha: float = 0.60,
    beta: float = 1.00,
) -> dict[str, Any]:
    """Compute stationary Hawkes intensity, endogenous flow fraction, and clustering variance multiplier."""
    if baseline_mu <= 0.0 or alpha < 0.0 or beta <= 0.0:
        raise ValueError("baseline_mu > 0, alpha >= 0, beta > 0 required")
    branching_ratio = alpha / beta
    if branching_ratio >= 1.0:
        raise ValueError("Super-critical Hawkes process (branching_ratio >= 1.0) is non-stationary")

    stationary_intensity = baseline_mu / (1.0 - branching_ratio)
    endogenous_share = (stationary_intensity - baseline_mu) / stationary_intensity
    variance_multiplier = 1.0 / ((1.0 - branching_ratio) ** 2)

    stationarity_err = abs(stationary_intensity * (1.0 - branching_ratio) - baseline_mu)
    endogenous_err = abs(endogenous_share - branching_ratio)

    return {
        "branching_ratio": branching_ratio,
        "stationary_intensity": stationary_intensity,
        "endogenous_share": endogenous_share,
        "variance_multiplier": variance_multiplier,
        "stationarity_conservation_error": stationarity_err,
        "endogenous_conservation_error": endogenous_err,
    }


def export_hawkes_order_flow_manifest() -> dict[str, Any]:
    """Sweep branching ratio n across 4 sub-critical regimes and verify exact invariants."""
    alphas = [0.15, 0.40, 0.65, 0.85]
    runs = [compute_hawkes_stationarity(baseline_mu=2.0, alpha=a, beta=1.0) for a in alphas]

    max_stat_err = max(r["stationarity_conservation_error"] for r in runs)
    max_endo_err = max(r["endogenous_conservation_error"] for r in runs)
    intensities = [r["stationary_intensity"] for r in runs]
    var_mults = [r["variance_multiplier"] for r in runs]

    stat_ok = max_stat_err < 1e-12
    endo_ok = max_endo_err < 1e-12
    int_monotone = all(intensities[i + 1] > intensities[i] for i in range(len(runs) - 1))
    var_monotone = all(var_mults[i + 1] > var_mults[i] for i in range(len(runs) - 1))
    all_gates = stat_ok and endo_ok and int_monotone and var_monotone

    return {
        "schema_version": "algo_labs.hawkes_order_flow_manifest.v1",
        "intensity_ladder": [round(x, 6) for x in intensities],
        "variance_multiplier_ladder": [round(x, 4) for x in var_mults],
        "max_stationarity_conservation_error": max_stat_err,
        "max_endogenous_conservation_error": max_endo_err,
        "gate_summary": {
            "stationary_intensity_conserved": stat_ok,
            "endogenous_share_equals_branching_ratio": endo_ok,
            "intensity_strictly_increasing_with_branching": int_monotone,
            "variance_clustering_strictly_increasing": var_monotone,
            "all_gates_passed": all_gates,
        },
    }
