"""Zero-dependency deterministic Portfolio Optimization & Market-Impact Lab.

Implements pure-Python stdlib institutional portfolio construction, optimal
execution, and capacity modeling for ``algorithmic-trading-first-principles``
and direct export to ``investments``:

1. Positive Semi-Definite (PSD) covariance checks and eigenvalue-clipping repair
   via symmetric Jacobi eigendecomposition (``is_psd_covariance``,
   ``ensure_psd_covariance``).
2. Hierarchical Risk Parity (HRP — López de Prado 2016): correlation distance,
   agglomerative clustering, quasi-diagonalization (seriation), and recursive
   bisection with inverse-variance cluster weights, plus out-of-sample Monte
   Carlo variance comparison against naive Markowitz under noisy finite-sample
   covariances.
3. Black-Litterman allocation with equilibrium prior ``Pi = delta * Sigma * w_mkt``,
   relative/absolute views ``(P, Q, Omega)``, exact Kalman/Woodbury posterior
   mean and covariance, 68%/95% uncertainty bands, and long-only simplex weights.
4. Almgren-Chriss market impact & optimal execution slicing comparing **TWAP**,
   **VWAP**, and **IS (Implementation Shortfall)** with exact quantity
   conservation and risk-cost frontier monotonicity in urgency ``lambda``.
5. Strategy capacity ceilings: max deployable AUM where impact drag reaches
   the target alpha budget, combined with hard ADV participation caps
   (``enforce_capacity_ceiling``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence


SOURCE_REPO = "algorithmic-trading-first-principles"
SCHEMA_VERSION = "algo_trading.portfolio_optimization_impact.v1"
TARGET_ENTRYPOINT = (
    "investments.investment_analysis.investing_os.cross_repo_pipeline."
    "run_unified_three_repo_pipeline"
)


# ---------------------------------------------------------------------------
# Pure-Python Linear Algebra & Symmetric Jacobi Eigendecomposition
# ---------------------------------------------------------------------------


def _validate_square_matrix(matrix: Sequence[Sequence[float]], name: str = "matrix") -> list[list[float]]:
    """Validate and copy a non-empty square finite matrix."""
    if not matrix:
        raise ValueError(f"{name} must be non-empty.")
    n = len(matrix)
    out: list[list[float]] = []
    for row in matrix:
        if len(row) != n:
            raise ValueError(f"{name} must be square ({n}x{n}).")
        parsed_row: list[float] = []
        for val in row:
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"{name} contains non-finite value: {val!r}")
            parsed_row.append(fval)
        out.append(parsed_row)
    return out


def _symmetrize(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    n = len(matrix)
    return [
        [0.5 * (float(matrix[i][j]) + float(matrix[j][i])) for j in range(n)]
        for i in range(n)
    ]


def _identity(n: int) -> list[list[float]]:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _transpose(a: Sequence[Sequence[float]]) -> list[list[float]]:
    if not a:
        return []
    rows = len(a)
    cols = len(a[0])
    return [[float(a[r][c]) for r in range(rows)] for c in range(cols)]


def _mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    if not a or not b:
        return []
    m = len(a)
    k = len(a[0])
    if len(b) != k:
        raise ValueError(f"Incompatible matrix dimensions: ({m}x{k}) and ({len(b)}x{len(b[0])}).")
    n = len(b[0])
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        row_a = a[i]
        row_out = out[i]
        for t in range(k):
            aik = float(row_a[t])
            if aik == 0.0:
                continue
            row_b = b[t]
            for j in range(n):
                row_out[j] += aik * float(row_b[j])
    return out


def _mat_vec(a: Sequence[Sequence[float]], v: Sequence[float]) -> list[float]:
    if not a:
        return []
    cols = len(a[0])
    if len(v) != cols:
        raise ValueError(f"Incompatible matrix-vector dimensions: ({len(a)}x{cols}) and ({len(v)},).")
    return [sum(float(a[i][j]) * float(v[j]) for j in range(cols)) for i in range(len(a))]


def _vec_dot(u: Sequence[float], v: Sequence[float]) -> float:
    if len(u) != len(v):
        raise ValueError(f"Vector length mismatch: {len(u)} vs {len(v)}.")
    return sum(float(x) * float(y) for x, y in zip(u, v))


def _quad_form(v: Sequence[float], a: Sequence[Sequence[float]]) -> float:
    return _vec_dot(v, _mat_vec(a, v))


def _mat_add(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    return [
        [float(a[i][j]) + float(b[i][j]) for j in range(len(a[0]))]
        for i in range(len(a))
    ]


def _mat_sub(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    return [
        [float(a[i][j]) - float(b[i][j]) for j in range(len(a[0]))]
        for i in range(len(a))
    ]


def _mat_scale(a: Sequence[Sequence[float]], scalar: float) -> list[list[float]]:
    s = float(scalar)
    return [[float(val) * s for val in row] for row in a]


def _solve_linear_system(a: Sequence[Sequence[float]], b: Sequence[float]) -> list[float]:
    """Solve ``A x = b`` via Gaussian elimination with partial pivoting."""
    n = len(a)
    if n == 0 or len(b) != n:
        raise ValueError("Incompatible dimensions for linear solve.")
    aug = [
        [float(a[i][j]) for j in range(n)] + [float(b[i])]
        for i in range(n)
    ]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) < 1e-14:
            raise ValueError("Matrix is singular or numerically ill-conditioned.")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_pivot = 1.0 / aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] *= inv_pivot
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _mat_inv(a: Sequence[Sequence[float]]) -> list[list[float]]:
    """Compute matrix inverse by solving ``A X = I``."""
    n = len(a)
    eye = _identity(n)
    cols = [_solve_linear_system(a, [eye[r][c] for r in range(n)]) for c in range(n)]
    return [[cols[c][r] for c in range(n)] for r in range(n)]


def _cholesky(a: Sequence[Sequence[float]]) -> list[list[float]]:
    """Lower-triangular Cholesky factor ``L`` such that ``L L^T = A``."""
    m = _symmetrize(_validate_square_matrix(a, "cholesky_input"))
    n = len(m)
    l_mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            acc = sum(l_mat[i][k] * l_mat[j][k] for k in range(j))
            if i == j:
                diag = m[i][i] - acc
                if diag < -1e-12:
                    raise ValueError(f"Matrix is not positive definite at index {i} (diag={diag}).")
                l_mat[i][j] = math.sqrt(max(0.0, diag))
            else:
                denom = l_mat[j][j]
                if denom <= 1e-15:
                    l_mat[i][j] = 0.0
                else:
                    l_mat[i][j] = (m[i][j] - acc) / denom
    return l_mat


def jacobi_eigendecomposition(
    matrix: Sequence[Sequence[float]],
    *,
    max_sweeps: int = 100,
    tol: float = 1e-12,
) -> tuple[list[float], list[list[float]]]:
    """Symmetric Jacobi eigendecomposition returning ``(eigenvalues, eigenvectors)``.

    ``eigenvalues`` are sorted descending. Column ``k`` of ``eigenvectors``
    (i.e. ``[eigenvectors[r][k] for r in range(n)]``) is the unit eigenvector
    corresponding to ``eigenvalues[k]``.
    """
    a = _symmetrize(_validate_square_matrix(matrix, "jacobi_input"))
    n = len(a)
    v = _identity(n)
    if n == 1:
        return [a[0][0]], v

    for _ in range(max_sweeps):
        # Find largest off-diagonal element
        max_off = 0.0
        p = 0
        q = 1
        for i in range(n):
            for j in range(i + 1, n):
                val = abs(a[i][j])
                if val > max_off:
                    max_off = val
                    p = i
                    q = j
        if max_off <= tol:
            break

        # Perform full cyclic sweep for rapid quadratic convergence
        for i in range(n - 1):
            for j in range(i + 1, n):
                aij = a[i][j]
                if abs(aij) <= tol:
                    continue
                tau = (a[j][j] - a[i][i]) / (2.0 * aij)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c

                aii = a[i][i]
                ajj = a[j][j]
                a[i][i] = aii - t * aij
                a[j][j] = ajj + t * aij
                a[i][j] = 0.0
                a[j][i] = 0.0

                for k in range(n):
                    if k == i or k == j:
                        continue
                    aik = a[i][k]
                    ajk = a[j][k]
                    a[i][k] = c * aik - s * ajk
                    a[k][i] = a[i][k]
                    a[j][k] = s * aik + c * ajk
                    a[k][j] = a[j][k]

                for k in range(n):
                    vik = v[k][i]
                    vjk = v[k][j]
                    v[k][i] = c * vik - s * vjk
                    v[k][j] = s * vik + c * vjk

    raw_eigs = [a[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda idx: raw_eigs[idx], reverse=True)
    sorted_eigs = [raw_eigs[idx] for idx in order]
    sorted_vecs = [[v[r][idx] for idx in order] for r in range(n)]
    return sorted_eigs, sorted_vecs


def is_psd_covariance(
    cov: Sequence[Sequence[float]],
    *,
    tol: float = 1e-9,
    symmetry_tol: float = 1e-8,
) -> tuple[bool, float]:
    """Check whether ``cov`` is symmetric and Positive Semi-Definite (PSD).

    Returns ``(is_psd, min_eigenvalue)``.
    """
    m = _validate_square_matrix(cov, "covariance")
    n = len(m)
    max_asym = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            asym = abs(m[i][j] - m[j][i])
            if asym > max_asym:
                max_asym = asym
    eigs, _ = jacobi_eigendecomposition(m)
    min_eig = min(eigs)
    return (max_asym <= symmetry_tol and min_eig >= -tol), min_eig


def ensure_psd_covariance(
    cov: Sequence[Sequence[float]],
    *,
    min_eigenvalue: float = 1e-8,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Repair a possibly non-PSD covariance matrix via eigenvalue clipping.

    Uses symmetric Jacobi eigendecomposition, clips all eigenvalues below
    ``min_eigenvalue``, reconstructs ``V diag(lambda_clipped) V^T``, and
    symmetrizes to eliminate floating-point asymmetry.
    """
    if min_eigenvalue <= 0.0:
        raise ValueError("min_eigenvalue must be strictly positive.")
    raw = _validate_square_matrix(cov, "covariance")
    was_psd, min_eig_before = is_psd_covariance(raw)
    eigs, vecs = jacobi_eigendecomposition(raw)
    n = len(raw)

    clipped_count = 0
    clipped_eigs: list[float] = []
    for lam in eigs:
        if lam < min_eigenvalue:
            clipped_eigs.append(float(min_eigenvalue))
            clipped_count += 1
        else:
            clipped_eigs.append(lam)

    # Reconstruct V @ diag(clipped_eigs) @ V^T
    reconstructed = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            val = sum(vecs[i][k] * clipped_eigs[k] * vecs[j][k] for k in range(n))
            reconstructed[i][j] = val
            reconstructed[j][i] = val

    # Frobenius norm of adjustment
    frob_sq = sum(
        (reconstructed[i][j] - raw[i][j]) ** 2
        for i in range(n)
        for j in range(n)
    )
    is_psd_after, min_eig_after = is_psd_covariance(reconstructed)
    diagnostics = {
        "was_psd": bool(was_psd),
        "is_psd_after": bool(is_psd_after),
        "min_eigenvalue_before": float(min_eig_before),
        "min_eigenvalue_after": float(min_eig_after),
        "clipped_eigenvalue_count": int(clipped_count),
        "frobenius_adjustment": math.sqrt(frob_sq),
    }
    return reconstructed, diagnostics


def compute_sample_covariance(returns_matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """Compute unbiased sample covariance matrix from a ``T x N`` returns table."""
    t_obs = len(returns_matrix)
    if t_obs < 2:
        raise ValueError("At least 2 observations are required for sample covariance.")
    n_assets = len(returns_matrix[0])
    if n_assets < 1:
        raise ValueError("At least 1 asset is required.")
    for row in returns_matrix:
        if len(row) != n_assets:
            raise ValueError("All return rows must have identical length.")

    means = [
        sum(float(returns_matrix[t][i]) for t in range(t_obs)) / t_obs
        for i in range(n_assets)
    ]
    cov = [[0.0] * n_assets for _ in range(n_assets)]
    denom = float(t_obs - 1)
    for i in range(n_assets):
        for j in range(i, n_assets):
            s = sum(
                (float(returns_matrix[t][i]) - means[i]) * (float(returns_matrix[t][j]) - means[j])
                for t in range(t_obs)
            )
            val = s / denom
            cov[i][j] = val
            cov[j][i] = val
    return cov


def shrink_covariance_to_diagonal(
    cov: Sequence[Sequence[float]],
    *,
    shrinkage: float = 0.25,
) -> list[list[float]]:
    """Linear shrinkage ``(1 - alpha) * Sigma + alpha * diag(Sigma)``."""
    if not (0.0 <= shrinkage <= 1.0):
        raise ValueError("shrinkage must be in [0, 1].")
    m = _symmetrize(_validate_square_matrix(cov, "covariance"))
    n = len(m)
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                out[i][j] = m[i][j]
            else:
                out[i][j] = (1.0 - shrinkage) * m[i][j]
    return out


def covariance_to_correlation(cov: Sequence[Sequence[float]]) -> tuple[list[list[float]], list[float]]:
    """Convert covariance matrix to ``(correlation_matrix, volatilities)``."""
    m = _symmetrize(_validate_square_matrix(cov, "covariance"))
    n = len(m)
    vols = [math.sqrt(max(m[i][i], 1e-18)) for i in range(n)]
    corr = [[0.0] * n for _ in range(n)]
    for i in range(n):
        corr[i][i] = 1.0
        for j in range(i + 1, n):
            rho = m[i][j] / (vols[i] * vols[j])
            rho = max(-1.0, min(1.0, rho))
            corr[i][j] = rho
            corr[j][i] = rho
    return corr, vols


def project_to_simplex(weights: Sequence[float]) -> list[float]:
    """Exact Euclidean projection onto the probability simplex ``{w >= 0, sum(w) = 1}``.

    Implements Duchi et al. (2008) O(N log N) projection.
    """
    if not weights:
        raise ValueError("weights must be non-empty.")
    v = [float(w) for w in weights]
    n = len(v)
    u = sorted(v, reverse=True)
    cssv = 0.0
    rho = -1
    theta = 0.0
    for i, ui in enumerate(u):
        cssv += ui
        t = (cssv - 1.0) / float(i + 1)
        if ui - t > 0.0:
            rho = i
            theta = t
    if rho == -1:
        return [1.0 / n] * n
    projected = [max(0.0, x - theta) for x in v]
    total = sum(projected)
    if total <= 0.0:
        return [1.0 / n] * n
    return [x / total for x in projected]


# ---------------------------------------------------------------------------
# Hierarchical Risk Parity (HRP — López de Prado 2016)
# ---------------------------------------------------------------------------


def correlation_distance_matrix(corr: Sequence[Sequence[float]]) -> list[list[float]]:
    """Compute López de Prado correlation distance ``d_ij = sqrt(0.5 * (1 - rho_ij))``."""
    n = len(corr)
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = math.sqrt(max(0.0, 0.5 * (1.0 - float(corr[i][j]))))
            dist[i][j] = d
            dist[j][i] = d
    return dist


def agglomerative_cluster_linkage(
    dist_matrix: Sequence[Sequence[float]],
    *,
    linkage: str = "single",
) -> list[tuple[int, int, float, int]]:
    """Pure-Python agglomerative hierarchical clustering.

    Supports ``single``, ``complete``, and ``average`` linkages.
    Returns ``N - 1`` merge tuples ``(left_id, right_id, merge_distance, cluster_size)``
    using canonical SciPy-compatible cluster IDs (leaves ``0..N-1``, merged nodes ``N..2N-2``).
    """
    if linkage not in ("single", "complete", "average"):
        raise ValueError(f"Unsupported linkage method: {linkage!r}")
    n = len(dist_matrix)
    if n < 2:
        return []

    # Active cluster id -> list of leaf indices
    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    # Pairwise distance between active clusters keyed by sorted (c1, c2)
    pair_dist: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            pair_dist[(i, j)] = float(dist_matrix[i][j])

    merges: list[tuple[int, int, float, int]] = []
    next_id = n

    for _ in range(n - 1):
        # Deterministic tie-breaking via (distance, c1, c2)
        best_pair = min(pair_dist.items(), key=lambda item: (item[1], item[0][0], item[0][1]))
        (c1, c2), min_d = best_pair
        leaves_1 = clusters.pop(c1)
        leaves_2 = clusters.pop(c2)
        merged_leaves = leaves_1 + leaves_2
        merges.append((c1, c2, float(min_d), len(merged_leaves)))

        # Remove obsolete pairs
        for key in list(pair_dist.keys()):
            if c1 in key or c2 in key:
                del pair_dist[key]

        # Compute distance from new cluster to each remaining active cluster
        for other_id, other_leaves in clusters.items():
            dists = [
                float(dist_matrix[a][b])
                for a in merged_leaves
                for b in other_leaves
            ]
            if linkage == "single":
                d_new = min(dists)
            elif linkage == "complete":
                d_new = max(dists)
            else:  # average (UPGMA)
                d_new = sum(dists) / float(len(dists))
            pair_key = (other_id, next_id) if other_id < next_id else (next_id, other_id)
            pair_dist[pair_key] = d_new

        clusters[next_id] = merged_leaves
        next_id += 1

    return merges


def quasi_diagonalize(
    linkage_matrix: Sequence[tuple[int, int, float, int]],
    n_assets: int,
) -> list[int]:
    """Seriate leaf asset indices by recursively expanding the linkage tree."""
    if n_assets <= 1:
        return list(range(n_assets))
    root = 2 * n_assets - 2
    order: list[int] = [root]
    while any(idx >= n_assets for idx in order):
        expanded: list[int] = []
        for idx in order:
            if idx < n_assets:
                expanded.append(idx)
            else:
                left, right, _, _ = linkage_matrix[idx - n_assets]
                expanded.append(left)
                expanded.append(right)
        order = expanded
    return order


def _cluster_inverse_variance_weights(cov: Sequence[Sequence[float]], indices: Sequence[int]) -> list[float]:
    inv_vars = [1.0 / max(float(cov[i][i]), 1e-12) for i in indices]
    total = sum(inv_vars)
    return [iv / total for iv in inv_vars]


def _cluster_variance(cov: Sequence[Sequence[float]], indices: Sequence[int]) -> float:
    w_ivp = _cluster_inverse_variance_weights(cov, indices)
    sub_cov = [[float(cov[i][j]) for j in indices] for i in indices]
    return max(_quad_form(w_ivp, sub_cov), 1e-18)


def compute_hrp_allocation(
    asset_names: Sequence[str],
    cov: Sequence[Sequence[float]],
    *,
    linkage: str = "single",
    min_eigenvalue: float = 1e-8,
) -> dict[str, Any]:
    """Compute López de Prado Hierarchical Risk Parity (HRP) portfolio weights.

    Guarantees exact simplex conservation (``w_i >= 0``, ``|sum(w) - 1| < 1e-9``)
    and repairs non-PSD covariance inputs automatically.
    """
    names = [str(name) for name in asset_names]
    n = len(names)
    if n == 0:
        raise ValueError("asset_names must be non-empty.")
    if len(cov) != n:
        raise ValueError("Covariance dimension must match number of assets.")

    psd_cov, psd_diag = ensure_psd_covariance(cov, min_eigenvalue=min_eigenvalue)
    if n == 1:
        w_vec = [1.0]
        ordered_indices = [0]
        merges: list[tuple[int, int, float, int]] = []
    else:
        corr, _ = covariance_to_correlation(psd_cov)
        dist = correlation_distance_matrix(corr)
        merges = agglomerative_cluster_linkage(dist, linkage=linkage)
        ordered_indices = quasi_diagonalize(merges, n)

        # Recursive bisection
        weights_by_idx: dict[int, float] = {idx: 1.0 for idx in ordered_indices}
        clusters_queue: list[list[int]] = [list(ordered_indices)]
        while clusters_queue:
            next_queue: list[list[int]] = []
            for cluster in clusters_queue:
                if len(cluster) <= 1:
                    continue
                mid = len(cluster) // 2
                left = cluster[:mid]
                right = cluster[mid:]
                v_left = _cluster_variance(psd_cov, left)
                v_right = _cluster_variance(psd_cov, right)
                alpha = 1.0 - (v_left / (v_left + v_right))
                for idx in left:
                    weights_by_idx[idx] *= alpha
                for idx in right:
                    weights_by_idx[idx] *= (1.0 - alpha)
                if len(left) > 1:
                    next_queue.append(left)
                if len(right) > 1:
                    next_queue.append(right)
            clusters_queue = next_queue

        raw_w = [max(0.0, weights_by_idx[i]) for i in range(n)]
        total_w = sum(raw_w)
        w_vec = [x / total_w for x in raw_w]

    port_var = _quad_form(w_vec, psd_cov)
    port_vol = math.sqrt(max(port_var, 0.0))
    sum_sq = sum(w * w for w in w_vec)
    effective_n = (1.0 / sum_sq) if sum_sq > 0.0 else 0.0
    weight_sum = sum(w_vec)

    return {
        "method": "hierarchical_risk_parity",
        "linkage": linkage,
        "weights": {names[i]: w_vec[i] for i in range(n)},
        "ordered_assets": [names[idx] for idx in ordered_indices],
        "portfolio_variance": port_var,
        "portfolio_volatility": port_vol,
        "effective_n": effective_n,
        "weight_sum": weight_sum,
        "simplex_error": abs(weight_sum - 1.0),
        "min_weight": min(w_vec),
        "psd_diagnostics": psd_diag,
        "linkage_steps": [
            {"left": left, "right": right, "distance": dist_val, "size": size}
            for left, right, dist_val, size in merges
        ],
    }


def compute_naive_markowitz_weights(
    asset_names: Sequence[str],
    cov: Sequence[Sequence[float]],
    *,
    long_only: bool = False,
    ridge_fallback: float = 1e-10,
) -> dict[str, Any]:
    """Compute naive Global Minimum Variance (GMV) Markowitz weights ``Sigma^-1 1 / (1^T Sigma^-1 1)``.

    When ``long_only=True``, projects the unconstrained GMV vector onto the
    probability simplex.
    """
    names = [str(name) for name in asset_names]
    n = len(names)
    if n == 0 or len(cov) != n:
        raise ValueError("Invalid asset_names or covariance dimensions.")

    m = _symmetrize(_validate_square_matrix(cov, "covariance"))
    ones = [1.0] * n
    try:
        inv_ones = _solve_linear_system(m, ones)
    except ValueError:
        reg = [[m[i][j] + (ridge_fallback if i == j else 0.0) for j in range(n)] for i in range(n)]
        inv_ones = _solve_linear_system(reg, ones)

    denom = sum(inv_ones)
    if abs(denom) < 1e-14:
        w_vec = [1.0 / n] * n
    else:
        w_vec = [x / denom for x in inv_ones]

    if long_only:
        w_vec = project_to_simplex(w_vec)

    port_var = max(_quad_form(w_vec, m), 0.0)
    weight_sum = sum(w_vec)
    return {
        "method": "naive_markowitz_gmv_long_only" if long_only else "naive_markowitz_gmv",
        "weights": {names[i]: w_vec[i] for i in range(n)},
        "portfolio_variance": port_var,
        "portfolio_volatility": math.sqrt(port_var),
        "weight_sum": weight_sum,
        "simplex_error": abs(weight_sum - 1.0),
        "min_weight": min(w_vec),
    }


def build_clustered_true_covariance(
    vols: Sequence[float],
    cluster_ids: Sequence[int],
    *,
    within_cluster_corr: float = 0.80,
    between_cluster_corr: float = 0.15,
) -> list[list[float]]:
    """Construct a realistic block-correlated true covariance matrix."""
    n = len(vols)
    if len(cluster_ids) != n or n < 2:
        raise ValueError("vols and cluster_ids must have equal length >= 2.")
    cov = [[0.0] * n for _ in range(n)]
    for i in range(n):
        cov[i][i] = float(vols[i]) ** 2
        for j in range(i + 1, n):
            rho = within_cluster_corr if cluster_ids[i] == cluster_ids[j] else between_cluster_corr
            val = rho * float(vols[i]) * float(vols[j])
            cov[i][j] = val
            cov[j][i] = val
    repaired, _ = ensure_psd_covariance(cov, min_eigenvalue=1e-8)
    return repaired


def _sample_multivariate_normal(
    true_cov: Sequence[Sequence[float]],
    n_obs: int,
    rng: random.Random,
    *,
    means: Sequence[float] | None = None,
) -> list[list[float]]:
    """Generate deterministic multivariate normal samples using Cholesky factorization."""
    n = len(true_cov)
    l_mat = _cholesky(true_cov)
    mu = [0.0] * n if means is None else [float(m) for m in means]
    samples: list[list[float]] = []
    for _ in range(n_obs):
        z = [rng.gauss(0.0, 1.0) for _ in range(n)]
        row = [
            mu[i] + sum(l_mat[i][k] * z[k] for k in range(i + 1))
            for i in range(n)
        ]
        samples.append(row)
    return samples


def evaluate_hrp_vs_markowitz_oos(
    asset_names: Sequence[str],
    true_cov: Sequence[Sequence[float]],
    *,
    sample_periods: int = 42,
    n_trials: int = 25,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run deterministic Monte Carlo trials comparing HRP vs. naive Markowitz OOS variance.

    In each trial, draws a finite sample of length ``sample_periods`` from
    ``N(0, true_cov)``, estimates the noisy sample covariance, fits HRP and
    naive Markowitz (unconstrained GMV and long-only simplex-projected GMV),
    and evaluates their true out-of-sample portfolio variance ``w^T Sigma_true w``.
    """
    if n_trials < 1 or sample_periods < len(asset_names) + 2:
        raise ValueError("n_trials must be >= 1 and sample_periods > n_assets + 1.")
    rng = random.Random(seed)
    names = [str(a) for a in asset_names]

    hrp_vars: list[float] = []
    mv_unconstrained_vars: list[float] = []
    mv_long_only_vars: list[float] = []
    hrp_beats_unconstrained = 0
    hrp_beats_long_only = 0

    for _ in range(n_trials):
        sample_returns = _sample_multivariate_normal(true_cov, sample_periods, rng)
        sample_cov = compute_sample_covariance(sample_returns)

        hrp_res = compute_hrp_allocation(names, sample_cov)
        mv_unc_res = compute_naive_markowitz_weights(names, sample_cov, long_only=False)
        mv_lo_res = compute_naive_markowitz_weights(names, sample_cov, long_only=True)

        w_hrp = [hrp_res["weights"][a] for a in names]
        w_mv_unc = [mv_unc_res["weights"][a] for a in names]
        w_mv_lo = [mv_lo_res["weights"][a] for a in names]

        v_hrp = _quad_form(w_hrp, true_cov)
        v_mv_unc = _quad_form(w_mv_unc, true_cov)
        v_mv_lo = _quad_form(w_mv_lo, true_cov)

        hrp_vars.append(v_hrp)
        mv_unconstrained_vars.append(v_mv_unc)
        mv_long_only_vars.append(v_mv_lo)

        if v_hrp < v_mv_unc:
            hrp_beats_unconstrained += 1
        if v_hrp < v_mv_lo:
            hrp_beats_long_only += 1

    mean_hrp = sum(hrp_vars) / float(n_trials)
    mean_mv_unc = sum(mv_unconstrained_vars) / float(n_trials)
    mean_mv_lo = sum(mv_long_only_vars) / float(n_trials)

    variance_reduction_vs_unconstrained_pct = (
        (1.0 - mean_hrp / mean_mv_unc) * 100.0 if mean_mv_unc > 0.0 else 0.0
    )
    variance_reduction_vs_long_only_pct = (
        (1.0 - mean_hrp / mean_mv_lo) * 100.0 if mean_mv_lo > 0.0 else 0.0
    )

    return {
        "n_trials": int(n_trials),
        "sample_periods": int(sample_periods),
        "seed": int(seed),
        "mean_oos_variance_hrp": mean_hrp,
        "mean_oos_variance_markowitz_unconstrained": mean_mv_unc,
        "mean_oos_variance_markowitz_long_only": mean_mv_lo,
        "hrp_win_rate_vs_unconstrained": hrp_beats_unconstrained / float(n_trials),
        "hrp_win_rate_vs_long_only": hrp_beats_long_only / float(n_trials),
        "variance_reduction_vs_unconstrained_pct": variance_reduction_vs_unconstrained_pct,
        "variance_reduction_vs_long_only_pct": variance_reduction_vs_long_only_pct,
        "hrp_strictly_improves_oos_variance": bool(mean_hrp < mean_mv_unc),
    }


# ---------------------------------------------------------------------------
# Black-Litterman with Uncertainty Bands
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlackLittermanView:
    """Single absolute or relative investor view for Black-Litterman."""

    name: str
    pick_weights: dict[str, float]
    expected_return: float
    confidence: float = 0.65
    omega_variance: float | None = None

    def __post_init__(self) -> None:
        if not self.pick_weights:
            raise ValueError(f"View {self.name!r} must specify non-empty pick_weights.")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"View {self.name!r} confidence must be in [0, 1], got {self.confidence}.")
        if self.omega_variance is not None and self.omega_variance <= 0.0:
            raise ValueError(f"View {self.name!r} omega_variance must be strictly positive.")


def compute_black_litterman_allocation(
    asset_names: Sequence[str],
    cov: Sequence[Sequence[float]],
    market_weights: Sequence[float] | dict[str, float],
    views: Sequence[BlackLittermanView] = (),
    *,
    risk_aversion_delta: float = 2.5,
    tau: float = 0.05,
    min_eigenvalue: float = 1e-8,
) -> dict[str, Any]:
    """Compute Black-Litterman posterior returns, uncertainty bands, and simplex weights.

    Uses the numerically stable Kalman/Woodbury form of the Black-Litterman master
    formula:
        ``Pi = delta * Sigma * w_mkt``
        ``S = P (tau * Sigma) P^T + Omega``
        ``K = (tau * Sigma) P^T S^-1``
        ``mu_BL = Pi + K (Q - P Pi)``
        ``M = (tau * Sigma) - K P (tau * Sigma)``
        ``Sigma_BL = Sigma + M``

    When no active views are supplied (or all views have ``confidence == 0``),
    the posterior collapses exactly to the equilibrium prior ``Pi`` and
    equilibrium weights ``w_mkt``.
    """
    names = [str(name) for name in asset_names]
    n = len(names)
    if n == 0 or len(cov) != n:
        raise ValueError("Invalid asset_names or covariance dimensions.")
    if risk_aversion_delta <= 0.0 or tau <= 0.0:
        raise ValueError("risk_aversion_delta and tau must be strictly positive.")

    psd_cov, psd_diag = ensure_psd_covariance(cov, min_eigenvalue=min_eigenvalue)

    if isinstance(market_weights, dict):
        w_mkt_raw = [float(market_weights[name]) for name in names]
    else:
        if len(market_weights) != n:
            raise ValueError("market_weights length must match asset_names.")
        w_mkt_raw = [float(w) for w in market_weights]
    w_mkt = project_to_simplex(w_mkt_raw)

    # Equilibrium implied excess returns: Pi = delta * Sigma * w_mkt
    pi = [risk_aversion_delta * x for x in _mat_vec(psd_cov, w_mkt)]
    tau_sigma = _mat_scale(psd_cov, tau)

    # Filter active views (confidence > 0 or explicit omega_variance)
    active_views: list[BlackLittermanView] = []
    for view in views:
        if view.omega_variance is not None or view.confidence > 0.0:
            active_views.append(view)

    view_diagnostics: list[dict[str, Any]] = []
    if not active_views:
        mu_bl = list(pi)
        posterior_mean_cov = [list(row) for row in tau_sigma]
    else:
        k_views = len(active_views)
        p_mat: list[list[float]] = []
        q_vec: list[float] = []
        omega_diag: list[float] = []
        name_to_idx = {name: i for i, name in enumerate(names)}

        for view in active_views:
            p_row = [0.0] * n
            for asset, weight in view.pick_weights.items():
                if asset not in name_to_idx:
                    raise ValueError(f"Unknown asset {asset!r} in view {view.name!r}.")
                p_row[name_to_idx[asset]] = float(weight)
            p_mat.append(p_row)
            q_vec.append(float(view.expected_return))

            # Base prior variance of the view: P_k (tau Sigma) P_k^T
            prior_view_var = max(_quad_form(p_row, tau_sigma), 1e-12)
            if view.omega_variance is not None:
                omega_k = float(view.omega_variance)
            else:
                # Monotonic confidence mapping: c -> 0 => omega -> inf; c -> 1 => omega -> 1e-6 * prior
                c = min(max(view.confidence, 1e-6), 1.0 - 1e-6)
                omega_k = prior_view_var * ((1.0 - c) / c)
            omega_diag.append(omega_k)
            view_diagnostics.append(
                {
                    "name": view.name,
                    "expected_return": float(view.expected_return),
                    "confidence": float(view.confidence),
                    "prior_view_return": _vec_dot(p_row, pi),
                    "prior_view_variance": prior_view_var,
                    "omega_variance": omega_k,
                }
            )

        p_t = _transpose(p_mat)
        tau_sigma_pt = _mat_mul(tau_sigma, p_t)
        p_tau_sigma_pt = _mat_mul(p_mat, tau_sigma_pt)
        s_mat = [
            [
                p_tau_sigma_pt[i][j] + (omega_diag[i] if i == j else 0.0)
                for j in range(k_views)
            ]
            for i in range(k_views)
        ]
        s_inv = _mat_inv(s_mat)
        kalman_gain = _mat_mul(tau_sigma_pt, s_inv)

        p_pi = _mat_vec(p_mat, pi)
        innovation = [q_vec[i] - p_pi[i] for i in range(k_views)]
        shift = _mat_vec(kalman_gain, innovation)
        mu_bl = [pi[i] + shift[i] for i in range(n)]

        # Posterior covariance of the expected return vector: M = tau*Sigma - K P (tau*Sigma)
        k_p_tau_sigma = _mat_mul(kalman_gain, _mat_mul(p_mat, tau_sigma))
        posterior_mean_cov = _symmetrize(_mat_sub(tau_sigma, k_p_tau_sigma))

    # Predictive covariance of asset returns: Sigma_BL = Sigma + M
    sigma_bl, sigma_bl_psd = ensure_psd_covariance(
        _mat_add(psd_cov, posterior_mean_cov),
        min_eigenvalue=min_eigenvalue,
    )

    # Optimal unconstrained weights scaled by (1 + tau) so zero-view recovers w_mkt exactly
    inv_sigma_bl_mu = _solve_linear_system(sigma_bl, mu_bl)
    scale = (1.0 + tau) / risk_aversion_delta
    w_unconstrained = [scale * x for x in inv_sigma_bl_mu]
    w_simplex = project_to_simplex(w_unconstrained)

    uncertainty_bands: dict[str, dict[str, float]] = {}
    for i, name in enumerate(names):
        se = math.sqrt(max(posterior_mean_cov[i][i], 0.0))
        mu_i = mu_bl[i]
        uncertainty_bands[name] = {
            "prior_return": pi[i],
            "posterior_return": mu_i,
            "return_shift": mu_i - pi[i],
            "posterior_std_error": se,
            "band_68_lower": mu_i - se,
            "band_68_upper": mu_i + se,
            "band_95_lower": mu_i - 1.96 * se,
            "band_95_upper": mu_i + 1.96 * se,
            "band_95_width": 2.0 * 1.96 * se,
        }

    port_expected_return = _vec_dot(w_simplex, mu_bl)
    port_variance = max(_quad_form(w_simplex, sigma_bl), 0.0)
    weight_sum = sum(w_simplex)

    return {
        "method": "black_litterman",
        "risk_aversion_delta": float(risk_aversion_delta),
        "tau": float(tau),
        "market_weights": {names[i]: w_mkt[i] for i in range(n)},
        "equilibrium_prior_returns": {names[i]: pi[i] for i in range(n)},
        "posterior_returns": {names[i]: mu_bl[i] for i in range(n)},
        "uncertainty_bands": uncertainty_bands,
        "unconstrained_weights": {names[i]: w_unconstrained[i] for i in range(n)},
        "weights": {names[i]: w_simplex[i] for i in range(n)},
        "weight_shifts_vs_market": {names[i]: w_simplex[i] - w_mkt[i] for i in range(n)},
        "posterior_mean_covariance": posterior_mean_cov,
        "posterior_predictive_covariance": sigma_bl,
        "portfolio_expected_return": port_expected_return,
        "portfolio_volatility": math.sqrt(port_variance),
        "weight_sum": weight_sum,
        "simplex_error": abs(weight_sum - 1.0),
        "min_weight": min(w_simplex),
        "views_applied": view_diagnostics,
        "psd_diagnostics": {
            "input_cov": psd_diag,
            "posterior_cov": sigma_bl_psd,
        },
    }


# ---------------------------------------------------------------------------
# Almgren-Chriss Market Impact & Optimal Execution Slicing (TWAP / VWAP / IS)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlmgrenChrissParams:
    """Parameters for discrete-time Almgren-Chriss optimal execution."""

    total_quantity: float  # shares or notional X > 0
    arrival_price: float = 100.0
    adv_quantity: float = 1_000_000.0
    daily_volatility: float = 0.02
    horizon_days: float = 1.0
    n_slices: int = 10
    permanent_impact_gamma: float = 0.10
    temporary_impact_eta: float = 0.25
    fixed_spread_bps: float = 2.5
    risk_aversion_lambda: float = 1e-6

    def __post_init__(self) -> None:
        if self.total_quantity <= 0.0:
            raise ValueError("total_quantity must be strictly positive.")
        if self.arrival_price <= 0.0:
            raise ValueError("arrival_price must be strictly positive.")
        if self.adv_quantity <= 0.0:
            raise ValueError("adv_quantity must be strictly positive.")
        if self.daily_volatility <= 0.0:
            raise ValueError("daily_volatility must be strictly positive.")
        if self.horizon_days <= 0.0:
            raise ValueError("horizon_days must be strictly positive.")
        if self.n_slices < 2:
            raise ValueError("n_slices must be >= 2.")
        if self.permanent_impact_gamma < 0.0 or self.temporary_impact_eta <= 0.0:
            raise ValueError("permanent_impact_gamma must be >= 0 and temporary_impact_eta > 0.")
        if self.fixed_spread_bps < 0.0 or self.risk_aversion_lambda < 0.0:
            raise ValueError("fixed_spread_bps and risk_aversion_lambda must be >= 0.")


def default_intraday_vwap_profile(n_slices: int) -> list[float]:
    """Generate a normalized U-shaped intraday volume profile summing to 1.0."""
    if n_slices < 2:
        raise ValueError("n_slices must be >= 2.")
    raw: list[float] = []
    for k in range(n_slices):
        u = (k + 0.5) / float(n_slices)  # in (0, 1)
        # U-shaped quadratic + slight open/close asymmetry (higher open/close volume)
        v = 0.65 + 2.6 * ((u - 0.5) ** 2) + (0.15 if k == 0 else 0.0) + (0.20 if k == n_slices - 1 else 0.0)
        raw.append(v)
    total = sum(raw)
    return [x / total for x in raw]


def _almgren_chriss_effective_coefficients(params: AlmgrenChrissParams) -> tuple[float, float, float, float, float]:
    """Return ``(tau, gamma_tilde, eta_tilde, eta_hat, eps_tilde)`` in price-per-unit terms."""
    tau = params.horizon_days / float(params.n_slices)
    sigma_price = params.daily_volatility * params.arrival_price
    gamma_tilde = params.permanent_impact_gamma * sigma_price / params.adv_quantity
    eta_tilde = params.temporary_impact_eta * sigma_price / params.adv_quantity
    eta_hat = max(eta_tilde - 0.5 * gamma_tilde * tau, 1e-12 * eta_tilde)
    eps_tilde = params.arrival_price * (params.fixed_spread_bps / 10_000.0)
    return tau, gamma_tilde, eta_tilde, eta_hat, eps_tilde


def evaluate_execution_schedule(
    slices: Sequence[float],
    params: AlmgrenChrissParams,
    *,
    strategy_name: str,
) -> dict[str, Any]:
    """Evaluate expected cost, timing variance, and utility of an execution schedule."""
    if len(slices) != params.n_slices:
        raise ValueError(f"Expected {params.n_slices} slices, got {len(slices)}.")
    x_list = [float(x) for x in slices]
    if any(x < -1e-12 for x in x_list):
        raise ValueError("Execution slices must be non-negative.")

    tau, gamma_tilde, _, eta_hat, eps_tilde = _almgren_chriss_effective_coefficients(params)
    sigma_price = params.daily_volatility * params.arrival_price

    x_total = params.total_quantity
    executed_total = sum(x_list)
    conservation_error = abs(executed_total - x_total)

    holdings: list[float] = [x_total]
    rem = x_total
    for xk in x_list:
        rem -= xk
        holdings.append(max(0.0, rem))

    permanent_cost_usd = 0.5 * gamma_tilde * (x_total ** 2)
    spread_cost_usd = eps_tilde * x_total
    temporary_cost_usd = (eta_hat / tau) * sum(xk * xk for xk in x_list)
    expected_cost_usd = permanent_cost_usd + spread_cost_usd + temporary_cost_usd

    # Timing risk variance: sigma_price^2 * tau * sum_{k=1}^{N-1} n_k^2
    variance_cost_usd2 = (sigma_price ** 2) * tau * sum(nk * nk for nk in holdings[1:-1])
    std_cost_usd = math.sqrt(max(variance_cost_usd2, 0.0))
    utility_usd = expected_cost_usd + params.risk_aversion_lambda * variance_cost_usd2

    notional_usd = x_total * params.arrival_price
    expected_cost_bps = (expected_cost_usd / notional_usd) * 10_000.0
    std_cost_bps = (std_cost_usd / notional_usd) * 10_000.0

    # Peak slice participation rate relative to pro-rata slice ADV
    slice_adv = params.adv_quantity * (tau / max(params.horizon_days, 1e-12))
    peak_slice_participation = max(xk / max(slice_adv, 1e-12) for xk in x_list)

    return {
        "strategy": strategy_name,
        "slices": x_list,
        "remaining_holdings": holdings,
        "total_quantity_target": x_total,
        "total_quantity_executed": executed_total,
        "quantity_conservation_error": conservation_error,
        "front_load_ratio_first_slice": x_list[0] / x_total,
        "permanent_cost_usd": permanent_cost_usd,
        "spread_cost_usd": spread_cost_usd,
        "temporary_cost_usd": temporary_cost_usd,
        "expected_cost_usd": expected_cost_usd,
        "expected_cost_bps": expected_cost_bps,
        "variance_cost_usd2": variance_cost_usd2,
        "std_cost_usd": std_cost_usd,
        "std_cost_bps": std_cost_bps,
        "utility_usd": utility_usd,
        "peak_slice_participation": peak_slice_participation,
    }


def compute_twap_schedule(params: AlmgrenChrissParams) -> dict[str, Any]:
    """Uniform Time-Weighted Average Price (TWAP) schedule."""
    slice_qty = params.total_quantity / float(params.n_slices)
    slices = [slice_qty] * params.n_slices
    return evaluate_execution_schedule(slices, params, strategy_name="TWAP")


def compute_vwap_schedule(
    params: AlmgrenChrissParams,
    *,
    volume_profile: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Volume-Weighted Average Price (VWAP) schedule following intraday volume profile."""
    if volume_profile is None:
        prof = default_intraday_vwap_profile(params.n_slices)
    else:
        if len(volume_profile) != params.n_slices:
            raise ValueError("volume_profile length must match params.n_slices.")
        if any(v < 0.0 for v in volume_profile) or sum(volume_profile) <= 0.0:
            raise ValueError("volume_profile must be non-negative with positive sum.")
        s = sum(volume_profile)
        prof = [float(v) / s for v in volume_profile]
    slices = [params.total_quantity * p for p in prof]
    result = evaluate_execution_schedule(slices, params, strategy_name="VWAP")
    result["volume_profile"] = prof
    return result


def compute_almgren_chriss_is_schedule(params: AlmgrenChrissParams) -> dict[str, Any]:
    """Discrete-time Almgren-Chriss optimal Implementation Shortfall (IS) schedule."""
    tau, _, _, eta_hat, _ = _almgren_chriss_effective_coefficients(params)
    sigma_price = params.daily_volatility * params.arrival_price
    n = params.n_slices
    t_horizon = params.horizon_days

    if params.risk_aversion_lambda <= 0.0:
        kappa = 0.0
        holdings = [params.total_quantity * (1.0 - k / float(n)) for k in range(n + 1)]
    else:
        kappa_tilde_sq = (params.risk_aversion_lambda * (sigma_price ** 2)) / eta_hat
        kappa = math.acosh(1.0 + 0.5 * kappa_tilde_sq * (tau ** 2)) / tau
        kt = kappa * t_horizon
        denom = -math.expm1(-2.0 * kt)
        if not math.isfinite(kappa) or kappa * tau > 700.0:
            # Extreme urgency: liquidate immediately in first slice
            holdings = [params.total_quantity] + [0.0] * n
        elif denom <= 0.0:
            # Negligible urgency limit reduces to TWAP
            holdings = [params.total_quantity * (1.0 - k / float(n)) for k in range(n + 1)]
        else:
            holdings = [params.total_quantity]
            for k in range(1, n):
                t_rem = max(0.0, t_horizon - k * tau)
                numer = -math.expm1(-2.0 * kappa * t_rem)
                ratio = math.exp(-kappa * k * tau) * (numer / denom)
                rem = min(holdings[-1], max(0.0, params.total_quantity * ratio))
                holdings.append(rem)
            holdings.append(0.0)

    slices = [holdings[k] - holdings[k + 1] for k in range(n)]
    result = evaluate_execution_schedule(slices, params, strategy_name="IS")
    result["kappa"] = kappa
    result["risk_aversion_lambda"] = params.risk_aversion_lambda
    return result


def compare_execution_schedules(
    params: AlmgrenChrissParams,
    *,
    frontier_lambdas: Sequence[float] = (0.0, 1e-7, 1e-6, 1e-5, 1e-4),
) -> dict[str, Any]:
    """Compare TWAP, VWAP, and IS schedules and compute the IS urgency frontier."""
    twap = compute_twap_schedule(params)
    vwap = compute_vwap_schedule(params)
    is_opt = compute_almgren_chriss_is_schedule(params)

    sorted_lambdas = sorted(float(lam) for lam in frontier_lambdas)
    frontier: list[dict[str, float]] = []
    for lam in sorted_lambdas:
        p_lam = AlmgrenChrissParams(
            total_quantity=params.total_quantity,
            arrival_price=params.arrival_price,
            adv_quantity=params.adv_quantity,
            daily_volatility=params.daily_volatility,
            horizon_days=params.horizon_days,
            n_slices=params.n_slices,
            permanent_impact_gamma=params.permanent_impact_gamma,
            temporary_impact_eta=params.temporary_impact_eta,
            fixed_spread_bps=params.fixed_spread_bps,
            risk_aversion_lambda=lam,
        )
        sched = compute_almgren_chriss_is_schedule(p_lam)
        frontier.append(
            {
                "lambda": lam,
                "expected_cost_usd": sched["expected_cost_usd"],
                "expected_cost_bps": sched["expected_cost_bps"],
                "variance_cost_usd2": sched["variance_cost_usd2"],
                "std_cost_bps": sched["std_cost_bps"],
                "front_load_ratio_first_slice": sched["front_load_ratio_first_slice"],
                "quantity_conservation_error": sched["quantity_conservation_error"],
            }
        )

    # Check monotonicity along the urgency frontier
    cost_non_decreasing = all(
        frontier[i + 1]["expected_cost_usd"] >= frontier[i]["expected_cost_usd"] - 1e-9
        for i in range(len(frontier) - 1)
    )
    variance_non_increasing = all(
        frontier[i + 1]["variance_cost_usd2"] <= frontier[i]["variance_cost_usd2"] + 1e-9
        for i in range(len(frontier) - 1)
    )
    front_load_non_decreasing = all(
        frontier[i + 1]["front_load_ratio_first_slice"] >= frontier[i]["front_load_ratio_first_slice"] - 1e-9
        for i in range(len(frontier) - 1)
    )

    return {
        "order_notional_usd": params.total_quantity * params.arrival_price,
        "adv_notional_usd": params.adv_quantity * params.arrival_price,
        "order_pct_of_adv": params.total_quantity / params.adv_quantity,
        "schedules": {
            "TWAP": twap,
            "VWAP": vwap,
            "IS": is_opt,
        },
        "is_dominates_twap_utility": bool(is_opt["utility_usd"] <= twap["utility_usd"] + 1e-9),
        "is_dominates_vwap_utility": bool(is_opt["utility_usd"] <= vwap["utility_usd"] + 1e-9),
        "risk_cost_frontier": frontier,
        "frontier_monotonicity": {
            "expected_cost_non_decreasing_in_lambda": cost_non_decreasing,
            "timing_variance_non_increasing_in_lambda": variance_non_increasing,
            "front_load_non_decreasing_in_lambda": front_load_non_decreasing,
            "all_monotonic": bool(
                cost_non_decreasing and variance_non_increasing and front_load_non_decreasing
            ),
        },
    }


# ---------------------------------------------------------------------------
# Strategy Capacity Ceilings & Enforcement
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrategyCapacitySpec:
    """Microstructure & alpha budget specification for strategy capacity modeling."""

    strategy_name: str
    gross_alpha_bps_annual: float
    annual_turnover: float
    portfolio_adv_usd: float
    daily_volatility: float = 0.015
    max_adv_participation: float = 0.05
    target_alpha_capture_floor: float = 0.50
    permanent_impact_gamma: float = 0.08
    temporary_impact_eta: float = 0.14
    spread_bps: float = 4.0
    rebalance_events_per_year: float = 52.0

    def __post_init__(self) -> None:
        if self.gross_alpha_bps_annual <= 0.0:
            raise ValueError("gross_alpha_bps_annual must be > 0.")
        if self.annual_turnover <= 0.0:
            raise ValueError("annual_turnover must be > 0.")
        if self.portfolio_adv_usd <= 0.0:
            raise ValueError("portfolio_adv_usd must be > 0.")
        if self.daily_volatility <= 0.0:
            raise ValueError("daily_volatility must be > 0.")
        if not (0.0 < self.max_adv_participation <= 1.0):
            raise ValueError("max_adv_participation must be in (0, 1].")
        if not (0.0 <= self.target_alpha_capture_floor < 1.0):
            raise ValueError("target_alpha_capture_floor must be in [0, 1).")
        if self.rebalance_events_per_year <= 0.0:
            raise ValueError("rebalance_events_per_year must be > 0.")
        if self.permanent_impact_gamma < 0.0:
            raise ValueError("permanent_impact_gamma must be >= 0.")
        if self.temporary_impact_eta < 0.0:
            raise ValueError("temporary_impact_eta must be >= 0.")
        if self.spread_bps < 0.0:
            raise ValueError("spread_bps must be >= 0.")
        if (0.5 * self.permanent_impact_gamma + self.temporary_impact_eta) <= 0.0:
            raise ValueError(
                "0.5 * permanent_impact_gamma + temporary_impact_eta must be > 0."
            )


def estimate_annual_impact_drag_bps(aum_usd: float, spec: StrategyCapacitySpec) -> dict[str, float]:
    """Compute annual market-impact drag (in bps of AUM) and participation rate."""
    if aum_usd < 0.0:
        raise ValueError("aum_usd must be non-negative.")
    rebalance_notional = aum_usd * (spec.annual_turnover / spec.rebalance_events_per_year)
    participation_rate = rebalance_notional / spec.portfolio_adv_usd
    impact_per_trade_bps = (
        spec.spread_bps
        + 10_000.0 * spec.daily_volatility * (
            0.5 * spec.permanent_impact_gamma + spec.temporary_impact_eta
        ) * participation_rate
    )
    annual_drag_bps = spec.annual_turnover * impact_per_trade_bps
    net_alpha_bps = spec.gross_alpha_bps_annual - annual_drag_bps
    return {
        "aum_usd": float(aum_usd),
        "rebalance_notional_usd": rebalance_notional,
        "adv_participation_rate": participation_rate,
        "impact_per_trade_bps": impact_per_trade_bps,
        "annual_impact_drag_bps": annual_drag_bps,
        "net_alpha_bps_annual": net_alpha_bps,
    }


def compute_strategy_capacity_ceiling(spec: StrategyCapacitySpec) -> dict[str, Any]:
    """Compute alpha-budget, breakeven, and ADV-capped max deployable AUM."""
    # annual_drag_bps(AUM) = annual_turnover * spread_bps + slope * AUM
    base_spread_drag_bps = spec.annual_turnover * spec.spread_bps
    impact_slope_bps_per_usd = (
        spec.annual_turnover
        * 10_000.0
        * spec.daily_volatility
        * (0.5 * spec.permanent_impact_gamma + spec.temporary_impact_eta)
        * (spec.annual_turnover / (spec.rebalance_events_per_year * spec.portfolio_adv_usd))
    )

    target_drag_budget_bps = (1.0 - spec.target_alpha_capture_floor) * spec.gross_alpha_bps_annual
    if target_drag_budget_bps <= base_spread_drag_bps:
        alpha_budget_aum_usd = 0.0
    else:
        alpha_budget_aum_usd = (target_drag_budget_bps - base_spread_drag_bps) / impact_slope_bps_per_usd

    if spec.gross_alpha_bps_annual <= base_spread_drag_bps:
        breakeven_aum_usd = 0.0
    else:
        breakeven_aum_usd = (spec.gross_alpha_bps_annual - base_spread_drag_bps) / impact_slope_bps_per_usd

    adv_cap_aum_usd = (
        spec.max_adv_participation
        * spec.portfolio_adv_usd
        * (spec.rebalance_events_per_year / spec.annual_turnover)
    )

    max_deployable_aum_usd = min(alpha_budget_aum_usd, adv_cap_aum_usd)
    binding_constraint = (
        "adv_participation_cap"
        if adv_cap_aum_usd < alpha_budget_aum_usd
        else "alpha_impact_budget"
    )
    at_ceiling = estimate_annual_impact_drag_bps(max_deployable_aum_usd, spec)

    return {
        "strategy_name": spec.strategy_name,
        "gross_alpha_bps_annual": spec.gross_alpha_bps_annual,
        "target_alpha_capture_floor": spec.target_alpha_capture_floor,
        "max_adv_participation": spec.max_adv_participation,
        "alpha_budget_aum_usd": alpha_budget_aum_usd,
        "breakeven_aum_usd": breakeven_aum_usd,
        "adv_cap_aum_usd": adv_cap_aum_usd,
        "max_deployable_aum_usd": max_deployable_aum_usd,
        "binding_constraint": binding_constraint,
        "metrics_at_ceiling": at_ceiling,
    }


def enforce_capacity_ceiling(
    target_aum_usd: float,
    capacity_report: dict[str, Any],
) -> dict[str, Any]:
    """Enforce hard capacity ceiling on a requested strategy AUM allocation."""
    if target_aum_usd < 0.0:
        raise ValueError("target_aum_usd must be non-negative.")
    ceiling = float(capacity_report["max_deployable_aum_usd"])
    if ceiling < 0.0:
        raise ValueError("capacity_report max_deployable_aum_usd must be non-negative.")

    if target_aum_usd <= ceiling:
        return {
            "strategy_name": capacity_report["strategy_name"],
            "requested_aum_usd": float(target_aum_usd),
            "max_deployable_aum_usd": ceiling,
            "approved_aum_usd": float(target_aum_usd),
            "excess_aum_usd": 0.0,
            "scale_factor": 1.0,
            "cap_breached": False,
            "binding_constraint": capacity_report["binding_constraint"],
            "status": "WITHIN_CAPACITY",
        }

    scale = (ceiling / float(target_aum_usd)) if target_aum_usd > 0.0 else 0.0
    return {
        "strategy_name": capacity_report["strategy_name"],
        "requested_aum_usd": float(target_aum_usd),
        "max_deployable_aum_usd": ceiling,
        "approved_aum_usd": ceiling,
        "excess_aum_usd": float(target_aum_usd) - ceiling,
        "scale_factor": scale,
        "cap_breached": True,
        "binding_constraint": capacity_report["binding_constraint"],
        "status": "CAPPED_AT_CAPACITY_CEILING",
    }


# ---------------------------------------------------------------------------
# Unified Investing OS Export & CLI
# ---------------------------------------------------------------------------


DEFAULT_ASSETS: tuple[str, ...] = (
    "US_LARGE_CAP",
    "US_TECH_GROWTH",
    "INTL_DEVELOPED",
    "EMERGING_MARKETS",
    "US_TREASURY_LONG",
    "IG_CORPORATE_CREDIT",
    "GOLD_COMMODITIES",
    "TIPS_INFLATION_BONDS",
)

DEFAULT_VOLS: tuple[float, ...] = (0.16, 0.21, 0.17, 0.20, 0.13, 0.11, 0.15, 0.10)
DEFAULT_CLUSTERS: tuple[int, ...] = (0, 0, 0, 0, 1, 1, 2, 1)
DEFAULT_MARKET_WEIGHTS: dict[str, float] = {
    "US_LARGE_CAP": 0.28,
    "US_TECH_GROWTH": 0.16,
    "INTL_DEVELOPED": 0.14,
    "EMERGING_MARKETS": 0.08,
    "US_TREASURY_LONG": 0.12,
    "IG_CORPORATE_CREDIT": 0.10,
    "GOLD_COMMODITIES": 0.06,
    "TIPS_INFLATION_BONDS": 0.06,
}


def export_portfolio_optimization_for_investing_os(
    *,
    seed: int = 2026,
    n_mc_trials: int = 25,
    sample_periods: int = 20,
    risk_aversion_delta: float = 2.5,
    bl_tau: float = 0.05,
    order_notional_usd: float = 5_000_000.0,
    adv_usd: float = 100_000_000.0,
    execution_slices: int = 10,
    urgency_lambda: float = 1e-6,
) -> dict[str, Any]:
    """Run the full Portfolio Optimization & Market-Impact lab and export for Investing OS."""
    asset_names = list(DEFAULT_ASSETS)
    true_cov = build_clustered_true_covariance(
        DEFAULT_VOLS,
        DEFAULT_CLUSTERS,
        within_cluster_corr=0.85,
        between_cluster_corr=0.15,
    )

    # 1. PSD hygiene verification on a deliberately perturbed non-PSD matrix
    perturbed_cov = [list(row) for row in true_cov]
    perturbed_cov[0][1] = 0.99 * DEFAULT_VOLS[0] * DEFAULT_VOLS[1]
    perturbed_cov[1][0] = perturbed_cov[0][1]
    perturbed_cov[0][2] = 0.99 * DEFAULT_VOLS[0] * DEFAULT_VOLS[2]
    perturbed_cov[2][0] = perturbed_cov[0][2]
    perturbed_cov[1][2] = -0.95 * DEFAULT_VOLS[1] * DEFAULT_VOLS[2]
    perturbed_cov[2][1] = perturbed_cov[1][2]
    repaired_perturbed, repair_diag = ensure_psd_covariance(perturbed_cov, min_eigenvalue=1e-8)
    repaired_ok, repaired_min_eig = is_psd_covariance(repaired_perturbed)

    # 2. HRP allocation on finite-sample covariance + OOS MC benchmark vs Markowitz
    rng = random.Random(seed)
    base_sample = _sample_multivariate_normal(true_cov, sample_periods, rng)
    sample_cov = compute_sample_covariance(base_sample)
    hrp_allocation = compute_hrp_allocation(asset_names, sample_cov, linkage="single")
    oos_benchmark = evaluate_hrp_vs_markowitz_oos(
        asset_names,
        true_cov,
        sample_periods=sample_periods,
        n_trials=n_mc_trials,
        seed=seed + 101,
    )
    hrp_allocation["oos_benchmark_vs_markowitz"] = oos_benchmark

    # 3. Black-Litterman allocation with explicit views and uncertainty bands
    bl_views = [
        BlackLittermanView(
            name="tech_outperforms_intl_developed",
            pick_weights={"US_TECH_GROWTH": 1.0, "INTL_DEVELOPED": -1.0},
            expected_return=0.035,
            confidence=0.70,
        ),
        BlackLittermanView(
            name="gold_inflation_hedge_absolute",
            pick_weights={"GOLD_COMMODITIES": 1.0},
            expected_return=0.065,
            confidence=0.55,
        ),
        BlackLittermanView(
            name="ig_credit_over_long_treasury",
            pick_weights={"IG_CORPORATE_CREDIT": 1.0, "US_TREASURY_LONG": -1.0},
            expected_return=0.015,
            confidence=0.60,
        ),
    ]
    bl_allocation = compute_black_litterman_allocation(
        asset_names,
        true_cov,
        DEFAULT_MARKET_WEIGHTS,
        bl_views,
        risk_aversion_delta=risk_aversion_delta,
        tau=bl_tau,
    )

    # 4. Almgren-Chriss optimal execution slicing (TWAP, VWAP, IS) + urgency frontier
    arrival_price = 100.0
    ac_params = AlmgrenChrissParams(
        total_quantity=order_notional_usd / arrival_price,
        arrival_price=arrival_price,
        adv_quantity=adv_usd / arrival_price,
        daily_volatility=0.02,
        horizon_days=1.0,
        n_slices=execution_slices,
        permanent_impact_gamma=0.10,
        temporary_impact_eta=0.25,
        fixed_spread_bps=2.5,
        risk_aversion_lambda=urgency_lambda,
    )
    execution_schedules = compare_execution_schedules(ac_params)

    # 5. Strategy capacity ceilings & hard ADV/alpha cap enforcement
    capacity_specs = [
        StrategyCapacitySpec(
            strategy_name="cross_sectional_momentum",
            gross_alpha_bps_annual=480.0,
            annual_turnover=6.0,
            portfolio_adv_usd=350_000_000.0,
            daily_volatility=0.016,
            max_adv_participation=0.05,
            target_alpha_capture_floor=0.50,
        ),
        StrategyCapacitySpec(
            strategy_name="quality_value_defensive",
            gross_alpha_bps_annual=320.0,
            annual_turnover=1.8,
            portfolio_adv_usd=500_000_000.0,
            daily_volatility=0.013,
            max_adv_participation=0.05,
            target_alpha_capture_floor=0.50,
        ),
        StrategyCapacitySpec(
            strategy_name="short_term_mean_reversion",
            gross_alpha_bps_annual=650.0,
            annual_turnover=24.0,
            portfolio_adv_usd=180_000_000.0,
            daily_volatility=0.020,
            max_adv_participation=0.04,
            target_alpha_capture_floor=0.50,
            rebalance_events_per_year=252.0,
        ),
    ]
    strategy_capacities = [compute_strategy_capacity_ceiling(spec) for spec in capacity_specs]
    enforcement_checks = [
        enforce_capacity_ceiling(cap["max_deployable_aum_usd"] * 1.5, cap)
        for cap in strategy_capacities
    ]

    # Gate checks
    simplex_ok = (
        hrp_allocation["simplex_error"] < 1e-9
        and hrp_allocation["min_weight"] >= -1e-12
        and bl_allocation["simplex_error"] < 1e-9
        and bl_allocation["min_weight"] >= -1e-12
    )
    psd_ok = (
        (not repair_diag["was_psd"])
        and repaired_ok
        and repaired_min_eig >= 0.0
        and hrp_allocation["psd_diagnostics"]["is_psd_after"]
        and bl_allocation["psd_diagnostics"]["posterior_cov"]["is_psd_after"]
    )
    hrp_oos_ok = bool(oos_benchmark["hrp_strictly_improves_oos_variance"])
    bl_bands_ok = all(
        band["band_95_lower"] <= band["band_68_lower"] <= band["posterior_return"] <= band["band_68_upper"] <= band["band_95_upper"]
        and band["posterior_std_error"] > 0.0
        for band in bl_allocation["uncertainty_bands"].values()
    )
    exec_ok = (
        all(
            sched["quantity_conservation_error"] < 1e-9
            for sched in execution_schedules["schedules"].values()
        )
        and execution_schedules["is_dominates_twap_utility"]
        and execution_schedules["is_dominates_vwap_utility"]
        and execution_schedules["frontier_monotonicity"]["all_monotonic"]
    )
    cap_ok = all(
        chk["cap_breached"]
        and abs(chk["approved_aum_usd"] - chk["max_deployable_aum_usd"]) < 1e-6
        and chk["status"] == "CAPPED_AT_CAPACITY_CEILING"
        for chk in enforcement_checks
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "source_repo": SOURCE_REPO,
        "target_entrypoint": TARGET_ENTRYPOINT,
        "config": {
            "seed": int(seed),
            "n_mc_trials": int(n_mc_trials),
            "sample_periods": int(sample_periods),
            "risk_aversion_delta": float(risk_aversion_delta),
            "bl_tau": float(bl_tau),
            "order_notional_usd": float(order_notional_usd),
            "adv_usd": float(adv_usd),
            "execution_slices": int(execution_slices),
            "urgency_lambda": float(urgency_lambda),
        },
        "psd_hygiene": {
            "perturbed_matrix_repair": repair_diag,
            "repaired_is_psd": bool(repaired_ok),
            "repaired_min_eigenvalue": float(repaired_min_eig),
        },
        "hrp_allocation": hrp_allocation,
        "black_litterman_allocation": bl_allocation,
        "execution_schedules": execution_schedules,
        "capacity_ceilings": {
            "strategies": strategy_capacities,
            "enforcement_checks": enforcement_checks,
        },
        "gate_summary": {
            "simplex_conservation_passed": bool(simplex_ok),
            "psd_covariance_hygiene_passed": bool(psd_ok),
            "hrp_beats_markowitz_oos_passed": bool(hrp_oos_ok),
            "bl_uncertainty_bands_valid": bool(bl_bands_ok),
            "execution_conservation_and_monotonicity_passed": bool(exec_ok),
            "capacity_ceiling_enforced_passed": bool(cap_ok),
            "all_gates_passed": bool(
                simplex_ok and psd_ok and hrp_oos_ok and bl_bands_ok and exec_ok and cap_ok
            ),
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Portfolio Optimization & Market-Impact Lab "
            "(PSD hygiene, HRP, Black-Litterman, Almgren-Chriss, Capacity Ceilings)."
        )
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic base PRNG seed.")
    parser.add_argument("--mc-trials", type=int, default=25, help="OOS Monte Carlo trials for HRP vs Markowitz.")
    parser.add_argument("--output", type=str, default=None, help="Optional file path to write JSON payload.")
    parser.add_argument("--compact", action="store_true", help="Emit compact single-line JSON.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    payload = export_portfolio_optimization_for_investing_os(
        seed=args.seed,
        n_mc_trials=args.mc_trials,
    )
    rendered = json.dumps(payload, indent=None if args.compact else 2, sort_keys=True)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
