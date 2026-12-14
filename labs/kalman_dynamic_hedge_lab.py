"""Kalman-Filter Dynamic Hedge-Ratio & State-Space Beta-Tracking Lab (v116 Wave).

Pure Python stdlib 2-state (alpha_t, beta_t) Kalman filter with Joseph-form covariance update:
- Observation model: y_t = alpha_t + beta_t * x_t + eps_t, Var(eps_t) = R
- State transition: theta_t = theta_{t-1} + eta_t, Cov(eta_t) = Q
- Joseph-form update guarantees exact symmetry & positive-definiteness (< 1e-12)
- Synthetic regime-shift verification: Kalman filter beats static OLS RMSE on mid-sample beta jump.
"""

from __future__ import annotations

import math
import random
from typing import Any


def run_kalman_dynamic_hedge(
    x_series: list[float],
    y_series: list[float],
    *,
    q_alpha: float = 1e-6,
    q_beta: float = 5e-3,
    r_obs: float = 1e-3,
) -> dict[str, Any]:
    """Run deterministic 2-state (alpha, beta) Kalman filter with Joseph-form covariance conservation."""
    n = len(x_series)
    if n < 10 or len(y_series) != n:
        raise ValueError("x_series and y_series must have matching length >= 10")

    alpha = 0.0
    beta = 1.0
    p00, p01, p10, p11 = 1.0, 0.0, 0.0, 1.0

    betas: list[float] = []
    alphas: list[float] = []
    innovations: list[float] = []
    max_sym_err = 0.0
    min_det = float("inf")

    for x_t, y_t in zip(x_series, y_series):
        # Predict covariance: P_pred = P + Q
        pp00 = p00 + q_alpha
        pp01 = p01
        pp10 = p10
        pp11 = p11 + q_beta

        # Observation H = [1, x_t]
        y_hat = alpha + beta * x_t
        v_t = y_t - y_hat
        s_t = pp00 + x_t * (pp01 + pp10) + (x_t * x_t) * pp11 + r_obs
        k0 = (pp00 + pp01 * x_t) / s_t
        k1 = (pp10 + pp11 * x_t) / s_t

        # State update
        alpha = alpha + k0 * v_t
        beta = beta + k1 * v_t

        # Joseph form: P = (I - K H) P_pred (I - K H)^T + K R K^T
        a00 = 1.0 - k0
        a01 = -k0 * x_t
        a10 = -k1
        a11 = 1.0 - k1 * x_t

        # M = A * P_pred
        m00 = a00 * pp00 + a01 * pp10
        m01 = a00 * pp01 + a01 * pp11
        m10 = a10 * pp00 + a11 * pp10
        m11 = a10 * pp01 + a11 * pp11

        # P = M * A^T + K R K^T
        p00 = m00 * a00 + m01 * a01 + k0 * r_obs * k0
        p01 = m00 * a10 + m01 * a11 + k0 * r_obs * k1
        p10 = m10 * a00 + m11 * a01 + k1 * r_obs * k0
        p11 = m10 * a10 + m11 * a11 + k1 * r_obs * k1

        max_sym_err = max(max_sym_err, abs(p01 - p10))
        det_p = p00 * p11 - p01 * p10
        min_det = min(min_det, det_p)

        alphas.append(alpha)
        betas.append(beta)
        innovations.append(v_t)

    return {
        "schema_version": "algo_labs.kalman_dynamic_hedge.v1",
        "observations": n,
        "alphas": alphas,
        "betas": betas,
        "innovations": innovations,
        "final_beta": round(betas[-1], 6),
        "max_covariance_symmetry_error": max_sym_err,
        "min_covariance_determinant": min_det,
        "psd_symmetry_conserved": max_sym_err < 1e-12 and min_det > 0.0,
    }


def export_kalman_dynamic_hedge_manifest(seed: int = 116) -> dict[str, Any]:
    """Generate deterministic beta regime-shift (0.8 -> 1.6) series and prove Kalman outperforms static OLS."""
    rng = random.Random(seed)
    n = 200
    x_series: list[float] = []
    y_series: list[float] = []
    true_betas: list[float] = []

    for t in range(n):
        b_true = 0.8 if t < 100 else 1.6
        x_t = rng.gauss(0.0, 0.025)
        y_t = b_true * x_t + rng.gauss(0.0, 0.005)
        x_series.append(x_t)
        y_series.append(y_t)
        true_betas.append(b_true)

    kf = run_kalman_dynamic_hedge(x_series, y_series, q_alpha=1e-7, q_beta=8e-3, r_obs=2.5e-5)

    # Static OLS slope over full sample
    mx = sum(x_series) / n
    my = sum(y_series) / n
    static_beta = sum((x - mx) * (y - my) for x, y in zip(x_series, y_series)) / sum(
        (x - mx) ** 2 for x in x_series
    )

    # Evaluate post-warmup (t >= 20) beta tracking RMSE
    kf_rmse = math.sqrt(
        sum((kf["betas"][t] - true_betas[t]) ** 2 for t in range(20, n)) / (n - 20)
    )
    ols_rmse = math.sqrt(
        sum((static_beta - true_betas[t]) ** 2 for t in range(20, n)) / (n - 20)
    )

    psd_ok = bool(kf["psd_symmetry_conserved"])
    beats_ols = kf_rmse < ols_rmse * 0.65
    tail_tracked = abs(kf["betas"][-1] - 1.6) < 0.20
    all_gates = psd_ok and beats_ols and tail_tracked

    return {
        "schema_version": "algo_labs.kalman_dynamic_hedge_manifest.v1",
        "seed": seed,
        "kalman_beta_rmse": round(kf_rmse, 6),
        "static_ols_beta_rmse": round(ols_rmse, 6),
        "static_ols_beta": round(static_beta, 6),
        "final_kalman_beta": kf["final_beta"],
        "gate_summary": {
            "psd_symmetry_conserved": psd_ok,
            "kalman_beats_static_ols": beats_ols,
            "regime_shift_tracked": tail_tracked,
            "all_gates_passed": all_gates,
        },
    }
