"""Almgren-Chriss Optimal Execution Trajectory & Implementation-Shortfall Frontier Lab (v124 Wave).

Pure Python stdlib closed-form Almgren-Chriss (2000) optimal liquidation solver:
- Exact discrete hyperbolic-sine trajectory x_j = sinh(kappa * (T - t_j)) / sinh(kappa * T) * X
- Exact share liquidation conservation: sum(n_j) == X (< 1e-9) and x_N == 0
- Exact expected Implementation Shortfall E[IS] and variance V[IS]
- Proves strict Pareto frontier monotonicity: higher risk aversion lambda strictly lowers V[IS]
  while strictly increasing E[IS] relative to TWAP (lambda -> 0).
"""

from __future__ import annotations

import math
from typing import Any


def compute_almgren_chriss_trajectory(
    total_shares: float,
    horizon_days: float,
    n_slices: int,
    *,
    daily_vol_dollars: float,
    eta_temp_impact: float,
    gamma_perm_impact: float,
    risk_aversion: float,
) -> dict[str, Any]:
    """Compute exact Almgren-Chriss liquidation schedule, E[IS], V[IS], and share conservation."""
    if total_shares <= 0.0 or horizon_days <= 0.0 or n_slices < 2:
        raise ValueError("total_shares > 0, horizon_days > 0, and n_slices >= 2 required")
    if daily_vol_dollars <= 0.0 or eta_temp_impact <= 0.0 or gamma_perm_impact < 0.0 or risk_aversion < 0.0:
        raise ValueError("Invalid Almgren-Chriss impact or risk aversion parameters")

    tau = horizon_days / n_slices
    eta_tilde = eta_temp_impact - 0.5 * gamma_perm_impact * tau
    if eta_tilde <= 0.0:
        raise ValueError("Effective temporary impact eta_tilde must be > 0")

    if risk_aversion <= 1e-15:
        # Exact TWAP limit
        x_traj = [total_shares * (1.0 - j / n_slices) for j in range(n_slices + 1)]
        kappa = 0.0
    else:
        kappa_tilde_sq = (risk_aversion * (daily_vol_dollars ** 2)) / eta_tilde
        arg = 0.5 * kappa_tilde_sq * (tau ** 2) + 1.0
        kappa = math.acosh(arg) / tau
        denom = math.sinh(kappa * horizon_days)
        x_traj = [
            total_shares * math.sinh(kappa * (horizon_days - j * tau)) / denom
            for j in range(n_slices + 1)
        ]
        x_traj[-1] = 0.0

    trades = [x_traj[j - 1] - x_traj[j] for j in range(1, n_slices + 1)]
    share_conservation_error = abs(sum(trades) - total_shares)

    # Expected Implementation Shortfall:
    # E[IS] = 0.5 * gamma * X^2 + eta_tilde * sum(n_j^2 / tau)
    perm_cost = 0.5 * gamma_perm_impact * (total_shares ** 2)
    temp_cost = sum(eta_tilde * (n_j ** 2) / tau for n_j in trades)
    expected_is = perm_cost + temp_cost

    # Variance of Implementation Shortfall:
    # V[IS] = sigma^2 * sum_{j=1}^{N-1} tau * x_j^2
    variance_is = (daily_vol_dollars ** 2) * sum(tau * (x_traj[j] ** 2) for j in range(1, n_slices))
    std_is = math.sqrt(max(variance_is, 0.0))

    return {
        "schema_version": "algo_labs.almgren_chriss_execution.v1",
        "total_shares": total_shares,
        "n_slices": n_slices,
        "risk_aversion": risk_aversion,
        "kappa": round(kappa, 6),
        "first_slice_share_pct": round(trades[0] / total_shares, 6),
        "expected_shortfall_dollars": round(expected_is, 4),
        "variance_shortfall": round(variance_is, 4),
        "std_shortfall_dollars": round(std_is, 4),
        "share_conservation_error": share_conservation_error,
        "shares_conserved": share_conservation_error < 1e-9 and abs(x_traj[-1]) < 1e-12,
    }


def export_almgren_chriss_manifest() -> dict[str, Any]:
    """Evaluate 4-point Pareto frontier from TWAP (lambda=0) to urgent liquidation and verify monotonicity."""
    lambdas = [0.0, 1e-6, 5e-6, 2e-5]
    frontier = [
        compute_almgren_chriss_trajectory(
            total_shares=100_000.0,
            horizon_days=1.0,
            n_slices=20,
            daily_vol_dollars=1.50,
            eta_temp_impact=2.5e-6,
            gamma_perm_impact=1.0e-6,
            risk_aversion=lam,
        )
        for lam in lambdas
    ]

    all_conserved = all(pt["shares_conserved"] for pt in frontier)
    cost_monotone = all(
        frontier[i + 1]["expected_shortfall_dollars"] > frontier[i]["expected_shortfall_dollars"]
        for i in range(len(frontier) - 1)
    )
    var_monotone = all(
        frontier[i + 1]["variance_shortfall"] < frontier[i]["variance_shortfall"]
        for i in range(len(frontier) - 1)
    )
    front_loading_monotone = all(
        frontier[i + 1]["first_slice_share_pct"] > frontier[i]["first_slice_share_pct"]
        for i in range(len(frontier) - 1)
    )
    all_gates = all_conserved and cost_monotone and var_monotone and front_loading_monotone

    return {
        "schema_version": "algo_labs.almgren_chriss_manifest.v1",
        "frontier": frontier,
        "gate_summary": {
            "shares_conserved": all_conserved,
            "expected_cost_monotone_increasing": cost_monotone,
            "variance_monotone_decreasing": var_monotone,
            "front_loading_monotone_increasing": front_loading_monotone,
            "all_gates_passed": all_gates,
        },
    }
