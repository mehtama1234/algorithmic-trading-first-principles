"""Black-Litterman Reverse-Optimized Equilibrium & View-Confidence Posterior Lab (v144 Wave).

Pure Python stdlib Black-Litterman (1992) Bayesian asset-allocation lab:
- Reverse-optimized equilibrium excess returns Pi = lambda * Sigma * w_mkt
- Posterior expected returns: mu_BL = [(tau Sigma)^-1 + P^T Omega^-1 P]^-1 [(tau Sigma)^-1 Pi + P^T Omega^-1 Q]
- Exact zero-view identity conservation: when Q == P * Pi, ||mu_BL - Pi||_inf < 1e-12
- Exact view-confidence monotonicity: tighter Omega strictly pulls P * mu_BL monotonically toward Q.
"""

from __future__ import annotations

from typing import Any


def _mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    r_a, c_a, c_b = len(a), len(a[0]), len(b[0])
    out = [[0.0] * c_b for _ in range(r_a)]
    for i in range(r_a):
        for k in range(c_a):
            aik = a[i][k]
            if aik != 0.0:
                for j in range(c_b):
                    out[i][j] += aik * b[k][j]
    return out


def _mat_vec(a: list[list[float]], v: list[float]) -> list[float]:
    return [sum(row[j] * v[j] for j in range(len(v))) for row in a]


def _transpose(a: list[list[float]]) -> list[list[float]]:
    return [[a[i][j] for i in range(len(a))] for j in range(len(a[0]))]


def _invert(mat: list[list[float]]) -> list[list[float]]:
    n = len(mat)
    aug = [list(map(float, mat[i])) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        if abs(pv) < 1e-15:
            raise ValueError("Singular matrix in Black-Litterman inversion")
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col:
                f = aug[r][col]
                if f != 0.0:
                    aug[r] = [aug[r][c] - f * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def compute_black_litterman_lab(
    cov: list[list[float]],
    w_mkt: list[float],
    p_mat: list[list[float]],
    q_vec: list[float],
    omega_diag: list[float],
    *,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
) -> dict[str, Any]:
    """Compute equilibrium Pi and Black-Litterman posterior mu_BL."""
    n = len(w_mkt)
    k = len(q_vec)
    pi = [risk_aversion * v for v in _mat_vec(cov, w_mkt)]

    tau_cov = [[tau * cov[i][j] for j in range(n)] for i in range(n)]
    inv_tau_cov = _invert(tau_cov)
    inv_omega = [[(1.0 / omega_diag[i]) if i == j else 0.0 for j in range(k)] for i in range(k)]

    pt = _transpose(p_mat)
    pt_inv_omega = _mat_mul(pt, inv_omega)
    pt_inv_omega_p = _mat_mul(pt_inv_omega, p_mat)

    lhs = [[inv_tau_cov[i][j] + pt_inv_omega_p[i][j] for j in range(n)] for i in range(n)]
    inv_lhs = _invert(lhs)

    rhs_prior = _mat_vec(inv_tau_cov, pi)
    rhs_view = _mat_vec(pt_inv_omega, q_vec)
    rhs = [rhs_prior[i] + rhs_view[i] for i in range(n)]

    mu_bl = _mat_vec(inv_lhs, rhs)
    view_posterior = _mat_vec(p_mat, mu_bl)
    return {
        "equilibrium_pi": pi,
        "posterior_mu": mu_bl,
        "view_posterior": view_posterior,
    }


def export_black_litterman_manifest() -> dict[str, Any]:
    """Verify zero-view identity conservation and strict view-confidence monotonicity."""
    cov = [
        [0.0256, 0.0120, 0.0020, 0.0060],
        [0.0120, 0.0225, 0.0015, 0.0050],
        [0.0020, 0.0015, 0.0049, 0.0010],
        [0.0060, 0.0050, 0.0010, 0.0196],
    ]
    w_mkt = [0.45, 0.25, 0.20, 0.10]
    # Relative view: Asset 0 outperforms Asset 1
    p_mat = [[1.0, -1.0, 0.0, 0.0]]

    # 1. Neutral view Q == P * Pi -> exact zero-view identity conservation
    pi_only = [2.5 * v for v in _mat_vec(cov, w_mkt)]
    q_neutral = _mat_vec(p_mat, pi_only)
    neutral_res = compute_black_litterman_lab(cov, w_mkt, p_mat, q_neutral, [0.0005])
    zero_view_err = max(abs(a - b) for a, b in zip(neutral_res["posterior_mu"], neutral_res["equilibrium_pi"]))

    # 2. Bullish view Q = +3.0% spread with increasing confidence (decreasing Omega)
    q_bull = [0.030]
    omegas = [0.0050, 0.0010, 0.0002, 0.00005]
    spreads = [
        compute_black_litterman_lab(cov, w_mkt, p_mat, q_bull, [om])["view_posterior"][0]
        for om in omegas
    ]
    monotone_toward_q = all(spreads[i + 1] > spreads[i] for i in range(len(spreads) - 1))
    bounded_by_q = spreads[-1] <= q_bull[0] + 1e-12 and spreads[-1] > 0.025

    zero_view_ok = zero_view_err < 1e-12
    all_gates = zero_view_ok and monotone_toward_q and bounded_by_q

    return {
        "schema_version": "algo_labs.black_litterman_manifest.v1",
        "zero_view_identity_error": zero_view_err,
        "confidence_ladder_spreads": [round(s, 6) for s in spreads],
        "gate_summary": {
            "zero_view_identity_conserved": zero_view_ok,
            "view_confidence_monotone": monotone_toward_q,
            "posterior_converges_to_view": bounded_by_q,
            "all_gates_passed": all_gates,
        },
    }
