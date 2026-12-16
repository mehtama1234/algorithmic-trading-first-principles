"""Hierarchical Risk Parity (HRP) Tree-Clustering & Recursive-Bisection Lab (v148 wave).

Implements López de Prado's 3-step HRP in pure Python stdlib:
  1. Single-linkage hierarchical clustering on correlation distance d_ij = sqrt(0.5*(1 - rho_ij))
  2. Quasi-diagonalization leaf ordering
  3. Recursive bisection with inverse-variance cluster allocation
Verifies exact simplex weight conservation (< 1e-12) and strict variance reduction vs. 1/N.
"""

from __future__ import annotations

import math
from typing import Any


def _cov_to_corr(cov: list[list[float]]) -> list[list[float]]:
    n = len(cov)
    stds = [math.sqrt(max(cov[i][i], 1e-18)) for i in range(n)]
    corr = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            corr[i][j] = max(-1.0, min(1.0, cov[i][j] / (stds[i] * stds[j])))
    return corr


def _single_linkage_order(corr: list[list[float]]) -> list[int]:
    """Agglomerative single-linkage clustering returning quasi-diagonal leaf order."""
    n = len(corr)
    dist = [
        [math.sqrt(max(0.0, 0.5 * (1.0 - corr[i][j]))) for j in range(n)]
        for i in range(n)
    ]
    clusters: list[list[int]] = [[i] for i in range(n)]
    while len(clusters) > 1:
        best_d = float("inf")
        best_pair = (0, 1)
        m = len(clusters)
        for a in range(m):
            for b in range(a + 1, m):
                d_ab = min(dist[i][j] for i in clusters[a] for j in clusters[b])
                if d_ab < best_d:
                    best_d = d_ab
                    best_pair = (a, b)
        a, b = best_pair
        merged = clusters[a] + clusters[b]
        clusters = [c for idx, c in enumerate(clusters) if idx not in (a, b)]
        clusters.append(merged)
    return clusters[0]


def _cluster_var(cov: list[list[float]], indices: list[int]) -> float:
    """Inverse-variance portfolio variance for a cluster subset."""
    inv_diag = [1.0 / max(cov[i][i], 1e-18) for i in indices]
    s = sum(inv_diag)
    w = [v / s for v in inv_diag]
    var = 0.0
    for a, i in enumerate(indices):
        for b, j in enumerate(indices):
            var += w[a] * w[b] * cov[i][j]
    return max(var, 1e-18)


def _portfolio_var(cov: list[list[float]], weights: list[float]) -> float:
    n = len(weights)
    total = 0.0
    for i in range(n):
        for j in range(n):
            total += weights[i] * weights[j] * cov[i][j]
    return total


def compute_hrp_weights(cov: list[list[float]]) -> dict[str, Any]:
    """Compute HRP weights via single-linkage quasi-diagonalization and recursive bisection."""
    n = len(cov)
    if n < 2:
        raise ValueError("cov must be at least 2x2")
    corr = _cov_to_corr(cov)
    order = _single_linkage_order(corr)

    weights = [1.0] * n
    queue: list[list[int]] = [order]
    while queue:
        next_q: list[list[int]] = []
        for cluster in queue:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left = cluster[:mid]
            right = cluster[mid:]
            v_left = _cluster_var(cov, left)
            v_right = _cluster_var(cov, right)
            alpha = 1.0 - v_left / (v_left + v_right)
            for idx in left:
                weights[idx] *= alpha
            for idx in right:
                weights[idx] *= (1.0 - alpha)
            if len(left) > 1:
                next_q.append(left)
            if len(right) > 1:
                next_q.append(right)
        queue = next_q

    hrp_var = _portfolio_var(cov, weights)
    ew_weights = [1.0 / n] * n
    ew_var = _portfolio_var(cov, ew_weights)
    return {
        "leaf_order": order,
        "weights": weights,
        "hrp_variance": hrp_var,
        "equal_weight_variance": ew_var,
    }


def export_hrp_manifest() -> dict[str, Any]:
    """Run deterministic 6-asset block-correlated regime and verify HRP gates."""
    # 3 high-vol correlated equity sleeves + 2 medium-vol credit sleeves + 1 low-vol treasury sleeve
    vols = [0.22, 0.24, 0.23, 0.12, 0.11, 0.06]
    corr = [
        [1.00, 0.85, 0.82, 0.35, 0.30, -0.20],
        [0.85, 1.00, 0.88, 0.32, 0.28, -0.18],
        [0.82, 0.88, 1.00, 0.30, 0.26, -0.15],
        [0.35, 0.32, 0.30, 1.00, 0.75, 0.10],
        [0.30, 0.28, 0.26, 0.75, 1.00, 0.15],
        [-0.20, -0.18, -0.15, 0.10, 0.15, 1.00],
    ]
    n = len(vols)
    cov = [[corr[i][j] * vols[i] * vols[j] for j in range(n)] for i in range(n)]

    res = compute_hrp_weights(cov)
    w = res["weights"]
    simplex_err = abs(sum(w) - 1.0)
    simplex_ok = simplex_err < 1e-12
    positive_ok = min(w) > 0.0
    var_dominates_ew = res["hrp_variance"] < res["equal_weight_variance"]
    treasury_gets_highest_weight = w[5] == max(w)
    all_gates = simplex_ok and positive_ok and var_dominates_ew and treasury_gets_highest_weight

    return {
        "schema_version": "algo_labs.hrp_recursive_bisection_manifest.v1",
        "leaf_order": res["leaf_order"],
        "weights": [round(x, 6) for x in w],
        "simplex_conservation_error": simplex_err,
        "hrp_annual_vol": round(math.sqrt(res["hrp_variance"]), 6),
        "equal_weight_annual_vol": round(math.sqrt(res["equal_weight_variance"]), 6),
        "gate_summary": {
            "simplex_weight_conserved": simplex_ok,
            "strictly_positive_weights": positive_ok,
            "hrp_beats_equal_weight_var": var_dominates_ew,
            "low_vol_diversifier_top_weight": treasury_gets_highest_weight,
            "all_gates_passed": all_gates,
        },
    }
