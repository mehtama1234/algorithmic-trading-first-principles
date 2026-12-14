"""Fama-MacBeth Two-Pass Cross-Sectional Factor Risk-Premium Lab (v112 Wave).

Pure Python stdlib deterministic OLS & Fama-MacBeth (1973) two-pass estimator:
- Cross-sectional OLS per period t: r_{i,t} = lambda_{0,t} + sum_k beta_{i,k} * lambda_{k,t} + eps_{i,t}
- Exact normal-equation residual orthogonality conservation (< 1e-9)
- Time-series mean factor risk premia, Fama-MacBeth SEs, t-statistics, and noise-factor rejection.
"""

from __future__ import annotations

import math
import random
from typing import Any


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Deterministic Gauss-Jordan elimination with partial pivoting."""
    n = len(b)
    mat = [list(map(float, row)) + [float(b[i])] for i, row in enumerate(a)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot_row][col]) < 1e-14:
            raise ValueError("Singular design matrix in cross-sectional OLS")
        mat[col], mat[pivot_row] = mat[pivot_row], mat[col]
        pivot = mat[col][col]
        mat[col] = [v / pivot for v in mat[col]]
        for r in range(n):
            if r != col:
                factor = mat[r][col]
                if factor != 0.0:
                    mat[r] = [mat[r][c] - factor * mat[col][c] for c in range(n + 1)]
    return [mat[i][n] for i in range(n)]


def run_cross_sectional_ols(
    betas: list[list[float]],
    returns: list[float],
) -> dict[str, Any]:
    """Run cross-sectional OLS with intercept: r = X * lambda + eps."""
    n = len(returns)
    if n < 5 or len(betas) != n:
        raise ValueError("betas and returns must have matching length >= 5")
    k = len(betas[0])
    p = k + 1
    x_rows = [[1.0] + [float(v) for v in row] for row in betas]
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for i in range(n):
        xi = x_rows[i]
        yi = float(returns[i])
        for a_idx in range(p):
            xty[a_idx] += xi[a_idx] * yi
            for b_idx in range(p):
                xtx[a_idx][b_idx] += xi[a_idx] * xi[b_idx]
    coeffs = _solve_linear_system(xtx, xty)
    residuals = [
        float(returns[i]) - sum(x_rows[i][j] * coeffs[j] for j in range(p))
        for i in range(n)
    ]
    orthogonality_err = max(
        abs(sum(x_rows[i][j] * residuals[i] for i in range(n))) / n
        for j in range(p)
    )
    return {
        "lambdas": coeffs,
        "residuals": residuals,
        "max_orthogonality_error": orthogonality_err,
    }


def run_fama_macbeth_two_pass(
    betas: list[list[float]],
    returns_by_period: list[list[float]],
    factor_names: list[str],
) -> dict[str, Any]:
    """Run Fama-MacBeth cross-sectional regressions across T periods and aggregate risk premia."""
    t_periods = len(returns_by_period)
    if t_periods < 10:
        raise ValueError("returns_by_period must have at least 10 periods")
    p = len(factor_names) + 1
    names = ["intercept"] + list(factor_names)
    series: list[list[float]] = [[] for _ in range(p)]
    max_orth_err = 0.0
    for r_t in returns_by_period:
        ols = run_cross_sectional_ols(betas, r_t)
        max_orth_err = max(max_orth_err, float(ols["max_orthogonality_error"]))
        for j in range(p):
            series[j].append(float(ols["lambdas"][j]))

    results: dict[str, dict[str, float]] = {}
    for j, name in enumerate(names):
        vals = series[j]
        mean_val = sum(vals) / t_periods
        var_val = sum((v - mean_val) ** 2 for v in vals) / (t_periods - 1)
        se_val = math.sqrt(var_val / t_periods)
        t_stat = mean_val / se_val if se_val > 1e-15 else 0.0
        results[name] = {
            "mean_premium": round(mean_val, 8),
            "std_error": round(se_val, 8),
            "t_stat": round(t_stat, 6),
        }

    return {
        "schema_version": "algo_labs.fama_macbeth_factor_premia.v1",
        "periods": t_periods,
        "assets": len(betas),
        "factor_premia": results,
        "max_orthogonality_error": max_orth_err,
        "orthogonality_conserved": max_orth_err < 1e-9,
    }


def export_fama_macbeth_manifest(seed: int = 112) -> dict[str, Any]:
    """Generate deterministic synthetic 3-factor + 1-noise panel and verify Fama-MacBeth recovery."""
    rng = random.Random(seed)
    n_assets = 40
    t_periods = 120
    factor_names = ["market", "value", "momentum", "pure_noise"]
    true_premia = [0.0065, 0.0040, 0.0050, 0.0]

    betas: list[list[float]] = []
    for _ in range(n_assets):
        betas.append([
            0.6 + 0.8 * rng.random(),
            rng.gauss(0.0, 1.0),
            rng.gauss(0.0, 1.0),
            rng.gauss(0.0, 1.0),
        ])

    returns_by_period: list[list[float]] = []
    for _ in range(t_periods):
        f_shocks = [rng.gauss(mu, 0.012) for mu in true_premia]
        r_t = []
        for i in range(n_assets):
            r_i = 0.002 + sum(betas[i][k] * f_shocks[k] for k in range(4)) + rng.gauss(0.0, 0.015)
            r_t.append(r_i)
        returns_by_period.append(r_t)

    fm = run_fama_macbeth_two_pass(betas, returns_by_period, factor_names)
    fp = fm["factor_premia"]
    orth_ok = bool(fm["orthogonality_conserved"])
    true_factors_positive_and_sig = all(
        fp[name]["mean_premium"] > 0.0 and fp[name]["t_stat"] > 2.0
        for name in ("market", "value", "momentum")
    )
    noise_rejected = abs(fp["pure_noise"]["t_stat"]) < 2.0
    all_gates = orth_ok and true_factors_positive_and_sig and noise_rejected

    return {
        "schema_version": "algo_labs.fama_macbeth_manifest.v1",
        "seed": seed,
        "summary": fm,
        "gate_summary": {
            "orthogonality_conserved": orth_ok,
            "true_factors_significant": true_factors_positive_and_sig,
            "noise_factor_rejected": noise_rejected,
            "all_gates_passed": all_gates,
        },
    }
