"""Almgren-Chriss Optimal Execution Trajectory & Implementation-Shortfall Frontier Lab (v152 wave).

Implements closed-form Almgren-Chriss (2000) optimal liquidation schedule in pure Python stdlib:
    x_k = X * sinh(kappa * (T - t_k)) / sinh(kappa * T)
    n_k = x_{k-1} - x_k
Verifies exact share-liquidation conservation (< 1e-9) and strict risk-aversion frontier monotonicity.
"""

from __future__ import annotations

import math
from typing import Any


def compute_almgren_chriss_trajectory(
    total_shares: float = 100_000.0,
    horizon_steps: int = 10,
    tau: float = 1.0,
    sigma: float = 0.02,
    eta: float = 2.5e-6,
    gamma: float = 1.0e-7,
    risk_aversion: float = 1.0e-6,
) -> dict[str, Any]:
    """Compute discrete Almgren-Chriss optimal trajectory, expected shortfall, and variance."""
    if total_shares <= 0.0 or horizon_steps < 2 or tau <= 0.0 or sigma <= 0.0 or eta <= 0.0:
        raise ValueError("Invalid Almgren-Chriss parameters")
    if risk_aversion < 0.0 or gamma < 0.0:
        raise ValueError("risk_aversion and gamma must be >= 0")

    t_total = horizon_steps * tau
    if risk_aversion == 0.0:
        # TWAP limit
        holdings = [total_shares * (1.0 - k / horizon_steps) for k in range(horizon_steps + 1)]
    else:
        eta_tilde = max(eta - 0.5 * gamma * tau, 1e-12)
        kappa_tilde_sq = (risk_aversion * sigma * sigma) / eta_tilde
        # Solve 2*(cosh(kappa*tau) - 1) = kappa_tilde_sq * tau^2
        arg = 1.0 + 0.5 * kappa_tilde_sq * (tau ** 2)
        kappa = math.acosh(max(arg, 1.0 + 1e-15)) / tau
        denom = math.sinh(kappa * t_total)
        holdings = [
            total_shares * math.sinh(kappa * (t_total - k * tau)) / denom
            for k in range(horizon_steps + 1)
        ]
    holdings[-1] = 0.0
    slices = [holdings[k - 1] - holdings[k] for k in range(1, horizon_steps + 1)]

    # Expected permanent + temporary market impact cost
    permanent_cost = 0.5 * gamma * (total_shares ** 2)
    temp_cost = sum((eta / tau) * (n_k ** 2) for n_k in slices)
    expected_cost = permanent_cost + temp_cost

    # Variance of implementation shortfall
    variance = sum((sigma ** 2) * tau * (holdings[k] ** 2) for k in range(1, horizon_steps))
    liquidation_err = abs(sum(slices) - total_shares)

    return {
        "holdings": holdings,
        "slices": slices,
        "front_load_fraction": slices[0] / total_shares,
        "expected_cost": expected_cost,
        "temp_impact_cost": temp_cost,
        "variance": variance,
        "liquidation_conservation_error": liquidation_err,
    }


def export_almgren_chriss_manifest() -> dict[str, Any]:
    """Sweep risk aversion lambda across 4 regimes and verify strict efficient-frontier monotonicity."""
    lambdas = [0.0, 2.0e-7, 1.0e-6, 5.0e-6]
    runs = [compute_almgren_chriss_trajectory(risk_aversion=lam) for lam in lambdas]

    max_liq_err = max(r["liquidation_conservation_error"] for r in runs)
    liq_ok = max_liq_err < 1e-9
    front_loads = [r["front_load_fraction"] for r in runs]
    costs = [r["expected_cost"] for r in runs]
    variances = [r["variance"] for r in runs]

    front_load_monotone = all(front_loads[i + 1] > front_loads[i] for i in range(len(runs) - 1))
    cost_monotone = all(costs[i + 1] > costs[i] for i in range(len(runs) - 1))
    var_monotone = all(variances[i + 1] < variances[i] for i in range(len(runs) - 1))
    all_gates = liq_ok and front_load_monotone and cost_monotone and var_monotone

    return {
        "schema_version": "algo_labs.almgren_chriss_manifest.v1",
        "max_liquidation_conservation_error": max_liq_err,
        "front_load_ladder": [round(x, 6) for x in front_loads],
        "expected_cost_ladder": [round(x, 4) for x in costs],
        "variance_ladder": [round(x, 4) for x in variances],
        "gate_summary": {
            "share_liquidation_conserved": liq_ok,
            "front_loading_monotone": front_load_monotone,
            "expected_cost_monotone": cost_monotone,
            "variance_strictly_decreasing": var_monotone,
            "all_gates_passed": all_gates,
        },
    }
