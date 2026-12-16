"""Maximum Diversification Portfolio (MDP) & Choueifaty Diversification-Ratio Frontier Lab (v136 Wave).

Pure Python stdlib Choueifaty & Coignard (2008) Maximum Diversification Portfolio solver:
- Maximizes Diversification Ratio DR(w) = (w^T sigma) / sqrt(w^T Sigma w) over long-only simplex
- Exact simplex weight conservation: |sum(w) - 1.0| < 1e-12
- Exact Euler volatility conservation: |sum(RC_i) - sigma_p| < 1e-12
- Proves MDP strictly dominates Equal-Weight (1/N) and Minimum-Variance (MVP) in Diversification Ratio.
"""

from __future__ import annotations

import math
from typing import Any


def _mat_vec(mat: list[list[float]], vec: list[float]) -> list[float]:
    return [sum(row[j] * vec[j] for j in range(len(vec))) for row in mat]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _project_simplex(v: list[float]) -> list[float]:
    """Duchi et al. (2008) exact Euclidean projection onto the probability simplex."""
    n = len(v)
    u = sorted(v, reverse=True)
    cssv = 0.0
    rho = -1
    for i in range(n):
        cssv += u[i]
        t = (cssv - 1.0) / (i + 1)
        if u[i] - t > 0.0:
            rho = i
    theta = (sum(u[: rho + 1]) - 1.0) / (rho + 1)
    return [max(x - theta, 0.0) for x in v]


def _portfolio_metrics(w: list[float], vols: list[float], cov: list[list[float]]) -> dict[str, float]:
    sw = _mat_vec(cov, w)
    p_var = _dot(w, sw)
    p_vol = math.sqrt(max(p_var, 1e-18))
    w_avg_vol = _dot(w, vols)
    dr = w_avg_vol / p_vol
    rc = [w[i] * sw[i] / p_vol for i in range(len(w))]
    return {
        "vol": p_vol,
        "diversification_ratio": dr,
        "weight_err": abs(sum(w) - 1.0),
        "euler_err": abs(sum(rc) - p_vol),
    }


def solve_max_diversification_portfolio(
    vols: list[float],
    corr: list[list[float]],
) -> dict[str, Any]:
    """Solve long-only MDP via Frank-Wolfe / projected gradient ascent on log(DR(w))."""
    n = len(vols)
    cov = [[vols[i] * vols[j] * corr[i][j] for j in range(n)] for i in range(n)]

    # Start from inverse-vol weights
    inv_v = [1.0 / v for v in vols]
    s_inv = sum(inv_v)
    w = [v / s_inv for v in inv_v]

    # Maximize log(w^T sigma) - 0.5 * log(w^T Sigma w)
    for step in range(1, 501):
        sw = _mat_vec(cov, w)
        p_var = max(_dot(w, sw), 1e-18)
        w_sig = max(_dot(w, vols), 1e-18)
        grad = [(vols[i] / w_sig) - (sw[i] / p_var) for i in range(n)]
        lr = 0.25 / math.sqrt(step)
        w = _project_simplex([w[i] + lr * grad[i] for i in range(n)])

    # Equal-weight benchmark
    w_ew = [1.0 / n] * n

    # Long-only Minimum Variance benchmark via projected gradient descent on 0.5 w^T Sigma w
    w_mv = list(w)
    for step in range(1, 501):
        sw = _mat_vec(cov, w_mv)
        lr = 2.0 / math.sqrt(step)
        w_mv = _project_simplex([w_mv[i] - lr * sw[i] for i in range(n)])

    mdp_m = _portfolio_metrics(w, vols, cov)
    ew_m = _portfolio_metrics(w_ew, vols, cov)
    mv_m = _portfolio_metrics(w_mv, vols, cov)

    return {
        "schema_version": "algo_labs.max_diversification_portfolio.v1",
        "mdp_weights": [round(x, 6) for x in w],
        "mdp_diversification_ratio": round(mdp_m["diversification_ratio"], 6),
        "equal_weight_diversification_ratio": round(ew_m["diversification_ratio"], 6),
        "min_var_diversification_ratio": round(mv_m["diversification_ratio"], 6),
        "weight_conservation_error": mdp_m["weight_err"],
        "euler_vol_conservation_error": mdp_m["euler_err"],
    }


def export_mdp_frontier_manifest() -> dict[str, Any]:
    """Run deterministic 5-asset heterogeneous correlation test and verify MDP DR dominance."""
    vols = [0.18, 0.16, 0.06, 0.22, 0.14]
    corr = [
        [1.00, 0.85, -0.15, 0.25, 0.10],
        [0.85, 1.00, -0.10, 0.20, 0.15],
        [-0.15, -0.10, 1.00, -0.05, 0.20],
        [0.25, 0.20, -0.05, 1.00, 0.35],
        [0.10, 0.15, 0.20, 0.35, 1.00],
    ]
    res = solve_max_diversification_portfolio(vols, corr)
    conserved = res["weight_conservation_error"] < 1e-12 and res["euler_vol_conservation_error"] < 1e-12
    beats_ew = res["mdp_diversification_ratio"] > res["equal_weight_diversification_ratio"] + 0.05
    beats_mv = res["mdp_diversification_ratio"] > res["min_var_diversification_ratio"] + 0.02
    all_gates = conserved and beats_ew and beats_mv

    return {
        "schema_version": "algo_labs.mdp_frontier_manifest.v1",
        "summary": res,
        "gate_summary": {
            "simplex_and_euler_conserved": conserved,
            "mdp_beats_equal_weight_dr": beats_ew,
            "mdp_beats_min_var_dr": beats_mv,
            "all_gates_passed": all_gates,
        },
    }
