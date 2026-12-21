"""Ornstein-Uhlenbeck Mean-Reversion Half-Life & Discrete AR(1) Pairs-Trading Lab (v172 wave).

Implements exact continuous-to-discrete Ornstein-Uhlenbeck analytics in pure Python stdlib:
    half_life = ln(2) / theta           -> exp(-theta * half_life) == 0.5
    Var_inf   = sigma^2 / (2 * theta)   -> 2 * theta * Var_inf == sigma^2
    phi       = exp(-theta * dt), Var_eps = Var_inf * (1 - phi^2)
Verifies exact invariants (< 1e-12) and strict monotonicity in mean-reversion speed theta.
"""

from __future__ import annotations

import math
from typing import Any


def compute_ou_pairs_analytics(
    theta: float = 2.0,
    sigma: float = 0.30,
    dt: float = 1.0 / 252.0,
) -> dict[str, Any]:
    """Compute OU half-life, stationary variance, discrete AR(1) mapping, and conservation errors."""
    if theta <= 0.0 or sigma <= 0.0 or dt <= 0.0:
        raise ValueError("theta, sigma, and dt must be > 0")

    half_life = math.log(2.0) / theta
    stat_var = (sigma ** 2) / (2.0 * theta)
    stat_std = math.sqrt(stat_var)
    phi = math.exp(-theta * dt)
    ar1_eps_var = stat_var * (1.0 - phi * phi)

    half_life_err = abs(math.exp(-theta * half_life) - 0.5)
    stat_var_err = abs(2.0 * theta * stat_var - (sigma ** 2))
    ar1_var_err = abs((ar1_eps_var / (1.0 - phi * phi)) - stat_var)

    return {
        "theta": theta,
        "half_life_years": half_life,
        "half_life_days": half_life * 252.0,
        "stationary_variance": stat_var,
        "stationary_std": stat_std,
        "ar1_phi": phi,
        "ar1_eps_var": ar1_eps_var,
        "half_life_conservation_error": half_life_err,
        "stat_var_conservation_error": stat_var_err,
        "ar1_var_conservation_error": ar1_var_err,
    }


def export_ou_mean_reversion_manifest() -> dict[str, Any]:
    """Sweep mean-reversion speed theta and verify exact OU/AR(1) conservation & monotonicity."""
    thetas = [0.5, 1.5, 3.0, 6.0]
    runs = [compute_ou_pairs_analytics(theta=th) for th in thetas]

    max_hl_err = max(r["half_life_conservation_error"] for r in runs)
    max_sv_err = max(r["stat_var_conservation_error"] for r in runs)
    max_ar_err = max(r["ar1_var_conservation_error"] for r in runs)

    half_lives = [r["half_life_days"] for r in runs]
    stat_vars = [r["stationary_variance"] for r in runs]

    hl_ok = max_hl_err < 1e-12
    sv_ok = max_sv_err < 1e-12
    ar_ok = max_ar_err < 1e-12
    hl_monotone = all(half_lives[i + 1] < half_lives[i] for i in range(len(runs) - 1))
    sv_monotone = all(stat_vars[i + 1] < stat_vars[i] for i in range(len(runs) - 1))
    all_gates = hl_ok and sv_ok and ar_ok and hl_monotone and sv_monotone

    return {
        "schema_version": "algo_labs.ou_mean_reversion_manifest.v1",
        "half_life_days_ladder": [round(x, 4) for x in half_lives],
        "max_conservation_error": max(max_hl_err, max_sv_err, max_ar_err),
        "gate_summary": {
            "half_life_identity_conserved": hl_ok,
            "stationary_variance_conserved": sv_ok,
            "discrete_ar1_variance_conserved": ar_ok,
            "half_life_strictly_decreasing": hl_monotone,
            "stationary_variance_strictly_decreasing": sv_monotone,
            "all_gates_passed": all_gates,
        },
    }
