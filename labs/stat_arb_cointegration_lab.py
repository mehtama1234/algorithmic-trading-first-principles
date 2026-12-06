"""Zero-dependency deterministic Stat-Arb & Cointegration Microstructure Lab.

Implements pure-Python stdlib statistical arbitrage, cointegration testing,
Ornstein-Uhlenbeck half-life estimation, Kalman-filter dynamic hedge ratios,
and causal out-of-sample (OOS) z-score backtesting with realistic microstructure
frictions for ``algorithmic-trading-first-principles`` and direct export to
``investments``:

1. Engle-Granger 2-Step Cointegration & Augmented Dickey-Fuller (ADF) Test:
   OLS cointegrating regression ``y_t = alpha + beta * x_t + eps_t`` followed by
   lagged residual ADF regression solved via pure-Python linear algebra, evaluated
   against MacKinnon finite-sample 2-variable critical values (1%, 5%, 10%).
2. Ornstein-Uhlenbeck (OU) Half-Life Estimation & Exact Discrete Generator:
   Discrete AR(1) regression ``delta_s_t = a + b * s_{t-1} + eta_t`` yielding
   ``phi = 1 + b``, ``theta = -ln(phi) / dt``, and ``half_life = ln(2) / theta``,
   cleanly flagging non-mean-reverting spreads (``is_mean_reverting = False``,
   ``half_life = None``) plus exact discrete OU simulation and recovery checks.
3. Kalman-Filter Dynamic Hedge Ratio:
   2-state linear-Gaussian state-space filter ``theta_t = [alpha_t, beta_t]^T``
   with Joseph-form covariance updates returning causal predicted states,
   filtered states, innovation spreads, innovation variances, and standardized
   innovations ``z_t``.
4. Causal OOS Z-Score Backtester with Microstructure Frictions & Breakdown
   Stop-Loss:
   Frozen ``StatArbCostModel`` dataclass with fail-closed validation, strict
   in-sample fit / OOS execution (zero look-ahead), spread + latency slippage +
   commission execution costs, per-bar short-leg borrow fees, cost monotonicity
   verification, and cointegration-breakdown stop-loss (``|z_t| >= stop_loss_z``
   or rolling ADF stationarity breach).
5. Pair Universe & 100% Decoy Rejection:
   Genuine cointegrated pairs pass ADF, have tradable OU half-lives, and produce
   positive net-of-cost OOS returns & Sharpe, while decoy controls (independent
   random walks, OOS structural-break pair, diverging unit-root pair) are
   rejected 100%.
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
SCHEMA_VERSION = "algo_trading.stat_arb_cointegration.v1"
TARGET_ENTRYPOINT = (
    "investments.investment_analysis.investing_os.cross_repo_pipeline."
    "run_unified_three_repo_pipeline"
)


# ---------------------------------------------------------------------------
# Fail-Closed Validation & Pure-Python Linear Algebra Helpers
# ---------------------------------------------------------------------------


def _validate_float(
    value: Any,
    name: str,
    *,
    allow_zero: bool = True,
    allow_negative: bool = True,
) -> float:
    """Validate a finite numeric scalar, rejecting booleans, NaN, and Inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number (got {type(value).__name__}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    if not allow_negative and fval < 0.0:
        raise ValueError(f"{name} must be non-negative (got {fval}).")
    if not allow_zero and fval == 0.0:
        raise ValueError(f"{name} must be non-zero (got {fval}).")
    return fval


def _validate_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate an integer scalar, rejecting booleans and floats."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (got {type(value).__name__}).")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {value}).")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {value}).")
    return value


def _validate_series(series: Sequence[float], name: str, *, min_len: int = 2) -> list[float]:
    """Validate a 1D numeric series of finite floats."""
    if isinstance(series, (str, bytes)):
        raise ValueError(f"{name} must be a numeric sequence, not {type(series).__name__}.")
    values = [_validate_float(v, f"{name}[{idx}]") for idx, v in enumerate(series)]
    if len(values) < min_len:
        raise ValueError(f"{name} must contain at least {min_len} observations (got {len(values)}).")
    return values


def _validate_pair(
    y: Sequence[float],
    x: Sequence[float],
    *,
    min_len: int = 20,
) -> tuple[list[float], list[float]]:
    """Validate two aligned numeric price/spread series."""
    yv = _validate_series(y, "y", min_len=min_len)
    xv = _validate_series(x, "x", min_len=min_len)
    if len(yv) != len(xv):
        raise ValueError(f"y and x must have equal length (got {len(yv)} vs {len(xv)}).")
    return yv, xv


def _invert_matrix(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """Invert a small square matrix using Gauss-Jordan elimination with partial pivoting."""
    n = len(matrix)
    if n == 0:
        raise ValueError("Matrix must be non-empty.")
    aug: list[list[float]] = [
        [float(matrix[i][j]) for j in range(n)] + [1.0 if i == j else 0.0 for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) < 1e-12:
            raise ValueError("Matrix is singular or numerically rank-deficient.")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_pivot = 1.0 / aug[col][col]
        row_col = aug[col]
        for j in range(2 * n):
            row_col[j] *= inv_pivot
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            row_r = aug[r]
            for j in range(2 * n):
                row_r[j] -= factor * row_col[j]
    return [row[n:] for row in aug]


def _ols_regression(design_x: Sequence[Sequence[float]], target_y: Sequence[float]) -> dict[str, Any]:
    """Pure-Python OLS solver returning coefficients, SEs, t-stats, and residual stats."""
    n = len(target_y)
    if n == 0 or len(design_x) != n:
        raise ValueError("Design matrix and target vector must be non-empty and aligned.")
    k = len(design_x[0])
    if k == 0 or n <= k:
        raise ValueError(f"Need n > k observations for OLS (got n={n}, k={k}).")

    # Normal equations: (X^T X) beta = X^T y
    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k
    for i in range(n):
        row = design_x[i]
        yi = target_y[i]
        for a in range(k):
            ra = row[a]
            xty[a] += ra * yi
            xtx_a = xtx[a]
            for b in range(a, k):
                xtx_a[b] += ra * row[b]
    for a in range(k):
        for b in range(a):
            xtx[a][b] = xtx[b][a]

    xtx_inv = _invert_matrix(xtx)
    beta = [sum(xtx_inv[a][b] * xty[b] for b in range(k)) for a in range(k)]

    residuals = [
        target_y[i] - sum(design_x[i][j] * beta[j] for j in range(k))
        for i in range(n)
    ]
    rss = sum(r * r for r in residuals)
    dof = n - k
    sigma2 = rss / dof

    std_errors: list[float] = []
    t_stats: list[float] = []
    for j in range(k):
        var_j = max(0.0, sigma2 * xtx_inv[j][j])
        se_j = math.sqrt(var_j)
        std_errors.append(se_j)
        if se_j <= 1e-15:
            t_stats.append(0.0 if abs(beta[j]) <= 1e-15 else math.copysign(1e6, beta[j]))
        else:
            t_stats.append(beta[j] / se_j)

    return {
        "coefficients": beta,
        "std_errors": std_errors,
        "t_stats": t_stats,
        "residuals": residuals,
        "rss": rss,
        "dof": dof,
        "sigma2": sigma2,
    }


def _mean_and_std(values: Sequence[float], *, ddof: int = 1) -> tuple[float, float]:
    """Compute sample mean and standard deviation."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mu = sum(values) / n
    if n <= ddof:
        return mu, 0.0
    var = sum((v - mu) ** 2 for v in values) / (n - ddof)
    return mu, math.sqrt(max(0.0, var))


# ---------------------------------------------------------------------------
# 1. Engle-Granger 2-Step Cointegration & Augmented Dickey-Fuller (ADF) Test
# ---------------------------------------------------------------------------


def mackinnon_eg_critical_values(n_obs: int, *, n_vars: int = 2) -> dict[str, float]:
    """MacKinnon (1994/2010) finite-sample Engle-Granger residual ADF critical values.

    Uses the constant-in-cointegrating-regression response surface:
    ``c(T) = beta_inf + beta_1 / T + beta_2 / T^2``.
    """
    t_eff = _validate_int(n_obs, "n_obs", min_value=10)
    nv = _validate_int(n_vars, "n_vars", min_value=1, max_value=2)
    inv_t = 1.0 / t_eff
    inv_t2 = inv_t * inv_t

    if nv == 2:
        # Engle-Granger 2-variable cointegration (constant, no trend)
        cv_1pct = -3.9001 - 10.534 * inv_t - 30.03 * inv_t2
        cv_5pct = -3.3377 - 5.967 * inv_t - 8.98 * inv_t2
        cv_10pct = -3.0462 - 4.069 * inv_t - 5.73 * inv_t2
    else:
        # Standard Dickey-Fuller (no constant, 1 variable)
        cv_1pct = -2.5657 - 1.960 * inv_t - 10.04 * inv_t2
        cv_5pct = -1.9410 - 0.2686 * inv_t - 3.365 * inv_t2
        cv_10pct = -1.6168 + 0.2656 * inv_t - 2.714 * inv_t2

    return {
        "critical_value_1pct": cv_1pct,
        "critical_value_5pct": cv_5pct,
        "critical_value_10pct": cv_10pct,
    }


def fit_ols_hedge_ratio(y: Sequence[float], x: Sequence[float]) -> dict[str, Any]:
    """Step 1 of Engle-Granger: OLS regression ``y_t = alpha + beta * x_t + eps_t``."""
    yv, xv = _validate_pair(y, x, min_len=10)
    n = len(yv)
    mean_x = sum(xv) / n
    mean_y = sum(yv) / n
    s_xx = sum((xi - mean_x) ** 2 for xi in xv)
    if s_xx <= 1e-12:
        raise ValueError("Regressor series x has zero variance; cannot fit OLS hedge ratio.")
    s_xy = sum((xv[i] - mean_x) * (yv[i] - mean_y) for i in range(n))
    s_yy = sum((yi - mean_y) ** 2 for yi in yv)

    beta = s_xy / s_xx
    alpha = mean_y - beta * mean_x
    residuals = [yv[i] - (alpha + beta * xv[i]) for i in range(n)]
    rss = sum(r * r for r in residuals)
    r_squared = 1.0 - (rss / s_yy) if s_yy > 1e-12 else 0.0

    return {
        "alpha": alpha,
        "beta": beta,
        "r_squared": r_squared,
        "residual_std": _mean_and_std(residuals, ddof=1)[1],
        "residuals": residuals,
        "n_obs": n,
    }


def augmented_dickey_fuller_test(
    residuals: Sequence[float],
    *,
    lag_order: int = 1,
    n_vars: int = 2,
) -> dict[str, Any]:
    """Step 2 of Engle-Granger: ADF test on cointegrating residuals.

    Estimates ``delta_e_t = gamma * e_{t-1} + sum_{k=1}^p phi_k * delta_e_{t-k} + u_t``
    without an intercept (since Step 1 OLS residuals are zero-mean) and evaluates
    ``t_ADF = gamma_hat / SE(gamma_hat)`` against MacKinnon critical values.
    """
    p = _validate_int(lag_order, "lag_order", min_value=0, max_value=12)
    min_needed = max(15, p + 12)
    eps = _validate_series(residuals, "residuals", min_len=min_needed)
    n = len(eps)

    diffs = [eps[t] - eps[t - 1] for t in range(1, n)]
    # Effective sample starts at index t = p + 1 in eps (index p in diffs)
    design_x: list[list[float]] = []
    target_y: list[float] = []
    for t in range(p + 1, n):
        row = [eps[t - 1]]
        for lag in range(1, p + 1):
            row.append(diffs[t - 1 - lag])
        design_x.append(row)
        target_y.append(diffs[t - 1])

    n_eff = len(target_y)
    cvs = mackinnon_eg_critical_values(n_eff, n_vars=n_vars)

    try:
        ols = _ols_regression(design_x, target_y)
        gamma = ols["coefficients"][0]
        gamma_se = ols["std_errors"][0]
        adf_stat = ols["t_stats"][0]
    except ValueError:
        # Degenerate constant/collinear residual series -> cannot claim cointegration
        gamma = 0.0
        gamma_se = 0.0
        adf_stat = 0.0

    is_1pct = adf_stat < cvs["critical_value_1pct"]
    is_5pct = adf_stat < cvs["critical_value_5pct"]
    is_10pct = adf_stat < cvs["critical_value_10pct"]

    if is_1pct:
        rejection_level = "1%"
    elif is_5pct:
        rejection_level = "5%"
    elif is_10pct:
        rejection_level = "10%"
    else:
        rejection_level = "none"

    return {
        "adf_stat": adf_stat,
        "gamma": gamma,
        "gamma_se": gamma_se,
        "lag_order": p,
        "n_obs_eff": n_eff,
        "critical_value_1pct": cvs["critical_value_1pct"],
        "critical_value_5pct": cvs["critical_value_5pct"],
        "critical_value_10pct": cvs["critical_value_10pct"],
        "is_stationary_1pct": is_1pct,
        "is_stationary_5pct": is_5pct,
        "is_stationary_10pct": is_10pct,
        "is_cointegrated": is_5pct,
        "rejection_level": rejection_level,
    }


def engle_granger_cointegration_test(
    y: Sequence[float],
    x: Sequence[float],
    *,
    lag_order: int = 1,
) -> dict[str, Any]:
    """Full 2-step Engle-Granger cointegration test between ``y`` and ``x``."""
    p = _validate_int(lag_order, "lag_order", min_value=0, max_value=12)
    yv, xv = _validate_pair(y, x, min_len=max(20, p + 12))
    step1 = fit_ols_hedge_ratio(yv, xv)
    step2 = augmented_dickey_fuller_test(step1["residuals"], lag_order=p, n_vars=2)
    return {
        "alpha": step1["alpha"],
        "beta": step1["beta"],
        "r_squared": step1["r_squared"],
        "residual_std": step1["residual_std"],
        "residuals": step1["residuals"],
        "adf_stat": step2["adf_stat"],
        "gamma": step2["gamma"],
        "gamma_se": step2["gamma_se"],
        "lag_order": step2["lag_order"],
        "n_obs_eff": step2["n_obs_eff"],
        "critical_value_1pct": step2["critical_value_1pct"],
        "critical_value_5pct": step2["critical_value_5pct"],
        "critical_value_10pct": step2["critical_value_10pct"],
        "is_cointegrated": step2["is_cointegrated"],
        "is_cointegrated_1pct": step2["is_stationary_1pct"],
        "is_cointegrated_10pct": step2["is_stationary_10pct"],
        "rejection_level": step2["rejection_level"],
    }


# ---------------------------------------------------------------------------
# 2. Ornstein-Uhlenbeck (OU) Half-Life Estimation & Exact Discrete Generator
# ---------------------------------------------------------------------------


def simulate_ou_process(
    *,
    n_bars: int,
    half_life: float,
    mu: float = 0.0,
    sigma: float = 1.0,
    dt: float = 1.0,
    s0: float | None = None,
    seed: int = 2026,
) -> list[float]:
    """Exact discrete-time Ornstein-Uhlenbeck (OU) process generator.

    Generates:
        ``s_{t+1} = mu + exp(-theta * dt) * (s_t - mu) + sigma_step * z_t``
    where ``theta = ln(2) / half_life`` and
    ``sigma_step = sigma * sqrt((1 - exp(-2 * theta * dt)) / (2 * theta))``.
    """
    n = _validate_int(n_bars, "n_bars", min_value=2)
    hl = _validate_float(half_life, "half_life", allow_zero=False, allow_negative=False)
    mu_f = _validate_float(mu, "mu")
    sigma_f = _validate_float(sigma, "sigma", allow_zero=True, allow_negative=False)
    dt_f = _validate_float(dt, "dt", allow_zero=False, allow_negative=False)
    seed_i = _validate_int(seed, "seed")

    theta = math.log(2.0) / hl
    phi = math.exp(-theta * dt_f)
    sigma_step = sigma_f * math.sqrt(max(0.0, (1.0 - phi * phi) / (2.0 * theta)))

    rng = random.Random(seed_i)
    current = mu_f if s0 is None else _validate_float(s0, "s0")
    out = [current]
    for _ in range(1, n):
        current = mu_f + phi * (current - mu_f) + sigma_step * rng.gauss(0.0, 1.0)
        out.append(current)
    return out


def estimate_ou_half_life(spread: Sequence[float], *, dt: float = 1.0) -> dict[str, Any]:
    """Estimate Ornstein-Uhlenbeck mean-reversion speed and half-life via AR(1) OLS.

    Fits ``delta_s_t = a + b * s_{t-1} + eta_t`` so ``phi = 1 + b``,
    ``theta = -ln(phi) / dt``, and ``half_life = ln(2) / theta``.
    Non-mean-reverting spreads (``phi >= 1`` or ``phi <= 0``) cleanly return
    ``is_mean_reverting = False`` and ``half_life = None``.
    """
    s = _validate_series(spread, "spread", min_len=10)
    dt_f = _validate_float(dt, "dt", allow_zero=False, allow_negative=False)

    n_pairs = len(s) - 1
    x_lag = s[:-1]
    y_diff = [s[t] - s[t - 1] for t in range(1, len(s))]

    mean_x = sum(x_lag) / n_pairs
    mean_y = sum(y_diff) / n_pairs
    s_xx = sum((xi - mean_x) ** 2 for xi in x_lag)
    if s_xx <= 1e-12:
        return {
            "is_mean_reverting": False,
            "half_life": None,
            "theta": 0.0,
            "phi": 1.0,
            "intercept_a": 0.0,
            "slope_b": 0.0,
            "equilibrium_mean": mean_x,
            "innovation_std": 0.0,
            "ou_sigma": 0.0,
            "r_squared": 0.0,
            "n_obs": n_pairs,
        }

    s_xy = sum((x_lag[i] - mean_x) * (y_diff[i] - mean_y) for i in range(n_pairs))
    s_yy = sum((yi - mean_y) ** 2 for yi in y_diff)

    b = s_xy / s_xx
    a = mean_y - b * mean_x
    phi = 1.0 + b

    resids = [y_diff[i] - (a + b * x_lag[i]) for i in range(n_pairs)]
    rss = sum(r * r for r in resids)
    innov_std = math.sqrt(rss / max(1, n_pairs - 2))
    r_squared = 1.0 - (rss / s_yy) if s_yy > 1e-12 else 0.0

    if not (0.0 < phi < 1.0):
        return {
            "is_mean_reverting": False,
            "half_life": None,
            "theta": 0.0,
            "phi": phi,
            "intercept_a": a,
            "slope_b": b,
            "equilibrium_mean": None,
            "innovation_std": innov_std,
            "ou_sigma": None,
            "r_squared": r_squared,
            "n_obs": n_pairs,
        }

    theta = -math.log(phi) / dt_f
    half_life = math.log(2.0) / theta
    eq_mean = -a / b
    ou_sigma = innov_std * math.sqrt((2.0 * theta) / max(1e-12, 1.0 - phi * phi))

    return {
        "is_mean_reverting": True,
        "half_life": half_life,
        "theta": theta,
        "phi": phi,
        "intercept_a": a,
        "slope_b": b,
        "equilibrium_mean": eq_mean,
        "innovation_std": innov_std,
        "ou_sigma": ou_sigma,
        "r_squared": r_squared,
        "n_obs": n_pairs,
    }


def verify_ou_half_life_recovery(
    *,
    true_half_lives: Sequence[float] = (5.0, 10.0, 20.0),
    n_bars: int = 8000,
    seed: int = 2026,
    max_rel_error: float = 0.25,
) -> dict[str, Any]:
    """Verify exact discrete OU half-life recovery across multiple true half-lives."""
    n = _validate_int(n_bars, "n_bars", min_value=100)
    seed_i = _validate_int(seed, "seed")
    tol = _validate_float(max_rel_error, "max_rel_error", allow_zero=False, allow_negative=False)

    cases: list[dict[str, Any]] = []
    all_passed = True
    for idx, true_hl in enumerate(true_half_lives):
        hl_f = _validate_float(true_hl, f"true_half_lives[{idx}]", allow_zero=False, allow_negative=False)
        series = simulate_ou_process(
            n_bars=n,
            half_life=hl_f,
            mu=0.0,
            sigma=1.5,
            dt=1.0,
            seed=seed_i + 101 * (idx + 1),
        )
        est = estimate_ou_half_life(series, dt=1.0)
        est_hl = est["half_life"]
        rel_err = abs(est_hl - hl_f) / hl_f if est_hl is not None else float("inf")
        passed = bool(est["is_mean_reverting"] and est_hl is not None and rel_err <= tol)
        if not passed:
            all_passed = False
        cases.append(
            {
                "true_half_life": hl_f,
                "estimated_half_life": est_hl,
                "relative_error": rel_err if math.isfinite(rel_err) else None,
                "is_mean_reverting": est["is_mean_reverting"],
                "passed": passed,
            }
        )

    return {
        "n_bars": n,
        "max_rel_error": tol,
        "cases": cases,
        "passed": all_passed,
    }


# ---------------------------------------------------------------------------
# 3. Kalman-Filter Dynamic Hedge Ratio (2-State Linear-Gaussian Filter)
# ---------------------------------------------------------------------------


def kalman_filter_hedge_ratio(
    y: Sequence[float],
    x: Sequence[float],
    *,
    process_noise_q: float = 1e-4,
    obs_noise_r: float = 1.0,
    initial_alpha: float = 0.0,
    initial_beta: float = 1.0,
    initial_cov: float = 1.0,
) -> dict[str, Any]:
    """2-state linear-Gaussian Kalman filter tracking ``theta_t = [alpha_t, beta_t]^T``.

    Transition: ``theta_t = theta_{t-1} + w_t``, ``w_t ~ N(0, diag(q, q))``
    Observation: ``y_t = [1, x_t] * theta_t + v_t``, ``v_t ~ N(0, r)``
    Uses Joseph-form covariance update for numerical stability and symmetry.
    """
    yv, xv = _validate_pair(y, x, min_len=10)
    q = _validate_float(process_noise_q, "process_noise_q", allow_zero=False, allow_negative=False)
    r = _validate_float(obs_noise_r, "obs_noise_r", allow_zero=False, allow_negative=False)
    a0 = _validate_float(initial_alpha, "initial_alpha")
    b0 = _validate_float(initial_beta, "initial_beta")
    p0 = _validate_float(initial_cov, "initial_cov", allow_zero=False, allow_negative=False)

    # State [alpha, beta] and 2x2 covariance P
    alpha = a0
    beta = b0
    p00, p01, p11 = p0, 0.0, p0

    alphas: list[float] = []
    betas: list[float] = []
    predicted_alphas: list[float] = []
    predicted_betas: list[float] = []
    innovation_spreads: list[float] = []
    innovation_variances: list[float] = []
    standardized_innovations: list[float] = []

    for yt, xt in zip(yv, xv):
        # Predict step: theta_{t|t-1} = theta_{t-1|t-1}, P_{t|t-1} = P_{t-1|t-1} + Q
        pred_alpha = alpha
        pred_beta = beta
        pp00 = p00 + q
        pp01 = p01
        pp11 = p11 + q

        # Causal innovation: e_t = y_t - (pred_alpha + pred_beta * x_t)
        y_hat = pred_alpha + pred_beta * xt
        innov = yt - y_hat
        s_var = pp00 + 2.0 * xt * pp01 + xt * xt * pp11 + r
        s_var = max(s_var, 1e-12)
        z_t = innov / math.sqrt(s_var)

        predicted_alphas.append(pred_alpha)
        predicted_betas.append(pred_beta)
        innovation_spreads.append(innov)
        innovation_variances.append(s_var)
        standardized_innovations.append(z_t)

        # Kalman gain: K = P_{t|t-1} H^T / S
        k0 = (pp00 + pp01 * xt) / s_var
        k1 = (pp01 + pp11 * xt) / s_var

        # State update
        alpha = pred_alpha + k0 * innov
        beta = pred_beta + k1 * innov

        # Joseph-form covariance update: P = (I - K H) P_{t|t-1} (I - K H)^T + K R K^T
        m00 = 1.0 - k0
        m01 = -k0 * xt
        m10 = -k1
        m11 = 1.0 - k1 * xt

        # A = (I - K H) * P_{t|t-1}
        a00 = m00 * pp00 + m01 * pp01
        a01 = m00 * pp01 + m01 * pp11
        a10 = m10 * pp00 + m11 * pp01
        a11 = m10 * pp01 + m11 * pp11

        # P_new = A * (I - K H)^T + K R K^T
        p00 = a00 * m00 + a01 * m01 + k0 * k0 * r
        p01 = a00 * m10 + a01 * m11 + k0 * k1 * r
        p11 = a10 * m10 + a11 * m11 + k1 * k1 * r

        alphas.append(alpha)
        betas.append(beta)

    _, innov_std = _mean_and_std(innovation_spreads, ddof=1)
    mean_abs_innov = sum(abs(e) for e in innovation_spreads) / len(innovation_spreads)

    return {
        "alphas": alphas,
        "betas": betas,
        "predicted_alphas": predicted_alphas,
        "predicted_betas": predicted_betas,
        "innovation_spreads": innovation_spreads,
        "innovation_variances": innovation_variances,
        "standardized_innovations": standardized_innovations,
        "final_alpha": alpha,
        "final_beta": beta,
        "mean_abs_innovation": mean_abs_innov,
        "innovation_std": innov_std,
    }


def verify_kalman_hedge_tracking(*, n_bars: int = 400, seed: int = 2026) -> dict[str, Any]:
    """Verify Kalman filter accurately tracks both static and drifting true hedge ratios."""
    n = _validate_int(n_bars, "n_bars", min_value=100)
    seed_i = _validate_int(seed, "seed")
    rng = random.Random(seed_i + 777)

    # Generate underlying x_t geometric random walk
    x = [100.0]
    for _ in range(1, n):
        x.append(x[-1] * math.exp(0.012 * rng.gauss(0.0, 1.0)))

    # Case 1: Static true hedge ratio beta = 1.35, alpha = 3.0
    true_static_beta = 1.35
    ou_static = simulate_ou_process(n_bars=n, half_life=8.0, mu=0.0, sigma=1.5, seed=seed_i + 778)
    y_static = [3.0 + true_static_beta * x[t] + ou_static[t] for t in range(n)]
    kf_static = kalman_filter_hedge_ratio(
        y_static,
        x,
        process_noise_q=1e-4,
        obs_noise_r=2.25,
        initial_alpha=0.0,
        initial_beta=1.0,
        initial_cov=4.0,
    )
    warmup = n // 4
    static_beta_rmse = math.sqrt(
        sum((kf_static["betas"][t] - true_static_beta) ** 2 for t in range(warmup, n)) / (n - warmup)
    )

    # Case 2: Drifting true hedge ratio beta_t from 1.00 -> 1.60
    true_drifting_betas = [1.0 + 0.6 * (t / (n - 1)) for t in range(n)]
    ou_drift = simulate_ou_process(n_bars=n, half_life=8.0, mu=0.0, sigma=1.5, seed=seed_i + 779)
    y_drift = [2.0 + true_drifting_betas[t] * x[t] + ou_drift[t] for t in range(n)]

    # Static OLS baseline fit on first half
    split = n // 2
    ols_first_half = fit_ols_hedge_ratio(y_drift[:split], x[:split])
    ols_oos_beta_rmse = math.sqrt(
        sum((ols_first_half["beta"] - true_drifting_betas[t]) ** 2 for t in range(split, n))
        / (n - split)
    )
    kf_drift = kalman_filter_hedge_ratio(
        y_drift,
        x,
        process_noise_q=1e-4,
        obs_noise_r=2.25,
        initial_alpha=0.0,
        initial_beta=1.0,
        initial_cov=4.0,
    )
    kalman_oos_beta_rmse = math.sqrt(
        sum((kf_drift["betas"][t] - true_drifting_betas[t]) ** 2 for t in range(split, n))
        / (n - split)
    )

    static_ok = static_beta_rmse < 0.08
    drifting_ok = kalman_oos_beta_rmse < 0.08 and kalman_oos_beta_rmse < 0.5 * ols_oos_beta_rmse

    return {
        "static_beta_rmse": static_beta_rmse,
        "drifting_kalman_oos_beta_rmse": kalman_oos_beta_rmse,
        "drifting_static_ols_oos_beta_rmse": ols_oos_beta_rmse,
        "kalman_rmse_improvement_ratio": ols_oos_beta_rmse / max(kalman_oos_beta_rmse, 1e-12),
        "static_tracking_passed": static_ok,
        "drifting_tracking_passed": drifting_ok,
        "passed": bool(static_ok and drifting_ok),
    }


# ---------------------------------------------------------------------------
# 4. Causal OOS Z-Score Backtester with Microstructure Frictions & Breakdown Stop-Loss
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StatArbCostModel:
    """Microstructure cost, signal threshold, and breakdown stop-loss configuration."""

    spread_bps: float = 2.0
    latency_slippage_bps: float = 1.5
    commission_bps: float = 0.5
    borrow_bps_annual: float = 150.0
    entry_z: float = 1.25
    exit_z: float = 0.25
    stop_loss_z: float = 4.0
    breakdown_adf_threshold: float = -1.5
    z_lookback: int = 30
    adf_rolling_window: int = 60
    periods_per_year: int = 252

    def __post_init__(self) -> None:
        _validate_float(self.spread_bps, "spread_bps", allow_zero=True, allow_negative=False)
        _validate_float(
            self.latency_slippage_bps, "latency_slippage_bps", allow_zero=True, allow_negative=False
        )
        _validate_float(self.commission_bps, "commission_bps", allow_zero=True, allow_negative=False)
        _validate_float(
            self.borrow_bps_annual, "borrow_bps_annual", allow_zero=True, allow_negative=False
        )
        entry_z = _validate_float(self.entry_z, "entry_z", allow_zero=False, allow_negative=False)
        exit_z = _validate_float(self.exit_z, "exit_z", allow_zero=True, allow_negative=False)
        stop_z = _validate_float(self.stop_loss_z, "stop_loss_z", allow_zero=False, allow_negative=False)
        if not (0.0 <= exit_z < entry_z < stop_z):
            raise ValueError(
                f"Thresholds must satisfy 0 <= exit_z < entry_z < stop_loss_z "
                f"(got exit_z={exit_z}, entry_z={entry_z}, stop_loss_z={stop_z})."
            )
        adf_thr = _validate_float(self.breakdown_adf_threshold, "breakdown_adf_threshold")
        if adf_thr >= 0.0:
            raise ValueError(
                f"breakdown_adf_threshold must be negative (got {adf_thr})."
            )
        _validate_int(self.z_lookback, "z_lookback", min_value=5)
        _validate_int(self.adf_rolling_window, "adf_rolling_window", min_value=25)
        _validate_int(self.periods_per_year, "periods_per_year", min_value=1)

    @property
    def execution_cost_bps_one_way(self) -> float:
        return self.spread_bps + self.latency_slippage_bps + self.commission_bps

    def to_dict(self) -> dict[str, Any]:
        return {
            "spread_bps": self.spread_bps,
            "latency_slippage_bps": self.latency_slippage_bps,
            "commission_bps": self.commission_bps,
            "borrow_bps_annual": self.borrow_bps_annual,
            "execution_cost_bps_one_way": self.execution_cost_bps_one_way,
            "entry_z": self.entry_z,
            "exit_z": self.exit_z,
            "stop_loss_z": self.stop_loss_z,
            "breakdown_adf_threshold": self.breakdown_adf_threshold,
            "z_lookback": self.z_lookback,
            "adf_rolling_window": self.adf_rolling_window,
            "periods_per_year": self.periods_per_year,
        }


def run_stat_arb_oos_backtest(
    y: Sequence[float],
    x: Sequence[float],
    *,
    cost_model: StatArbCostModel | None = None,
    train_ratio: float = 0.5,
    use_kalman: bool = True,
    kalman_q: float = 1e-4,
    kalman_r: float | None = None,
    lag_order: int = 1,
) -> dict[str, Any]:
    """Strict causal out-of-sample z-score backtester with microstructure costs.

    - Fits Engle-Granger OLS, ADF, and OU half-life strictly on ``0:split``.
    - Trades strictly on ``split:N`` using causal signals (no look-ahead):
      position chosen at bar ``t`` earns spread return from ``t`` to ``t+1``.
    - Applies spread + latency slippage + commission on position turnover and
      per-bar short-leg borrow fee while holding a position.
    - Halts trading immediately if ``|z_t| >= stop_loss_z`` or if rolling causal
      ADF breaches ``breakdown_adf_threshold`` (with patience=2 checks to prevent
      single-window false positives on stationary spreads).
    """
    cfg = cost_model if cost_model is not None else StatArbCostModel()
    if not isinstance(cfg, StatArbCostModel):
        raise ValueError("cost_model must be a StatArbCostModel instance.")
    tr = _validate_float(train_ratio, "train_ratio", allow_zero=False, allow_negative=False)
    if not (0.2 <= tr <= 0.8):
        raise ValueError(f"train_ratio must be in [0.2, 0.8] (got {tr}).")
    q = _validate_float(kalman_q, "kalman_q", allow_zero=False, allow_negative=False)
    p = _validate_int(lag_order, "lag_order", min_value=0, max_value=12)

    yv, xv = _validate_pair(y, x, min_len=80)
    n = len(yv)
    split = int(n * tr)
    if split < 30 or (n - split) < 30:
        raise ValueError(f"Both train ({split}) and OOS ({n - split}) splits must be >= 30 bars.")

    # Step 1: In-sample calibration (0:split ONLY)
    eg_is = engle_granger_cointegration_test(yv[:split], xv[:split], lag_order=p)
    ou_is = estimate_ou_half_life(eg_is["residuals"], dt=1.0)
    is_resid_mean, is_resid_std = _mean_and_std(eg_is["residuals"], ddof=1)
    is_resid_std = max(is_resid_std, 1e-6)

    # Step 2: Causal hedge ratio & z-score series
    if use_kalman:
        r_obs = (
            _validate_float(kalman_r, "kalman_r", allow_zero=False, allow_negative=False)
            if kalman_r is not None
            else max(is_resid_std * is_resid_std, 1e-6)
        )
        # Initialize Kalman with in-sample OLS parameters (strictly from 0:split)
        kf = kalman_filter_hedge_ratio(
            yv,
            xv,
            process_noise_q=q,
            obs_noise_r=r_obs,
            initial_alpha=eg_is["alpha"],
            initial_beta=eg_is["beta"],
            initial_cov=0.25,
        )
        causal_betas = kf["predicted_betas"]
        causal_spreads = kf["innovation_spreads"]
        causal_z = kf["standardized_innovations"]
    else:
        alpha_is = eg_is["alpha"]
        beta_is = eg_is["beta"]
        causal_betas = [beta_is] * n
        causal_spreads = [yv[t] - (alpha_is + beta_is * xv[t]) for t in range(n)]
        causal_z = [(s - is_resid_mean) / is_resid_std for s in causal_spreads]

    # Step 3: Strictly OOS execution loop (t = split .. n - 1)
    exec_cost_rate = cfg.execution_cost_bps_one_way / 10_000.0
    borrow_rate_per_bar = (cfg.borrow_bps_annual / 10_000.0) / cfg.periods_per_year

    pos = 0.0
    breakdown_halted = False
    breakdown_reason: str | None = None
    breakdown_bar: int | None = None
    stop_loss_triggers = 0
    rolling_adf_breaches = 0
    consecutive_adf_breaches = 0
    n_trades = 0
    bars_in_market = 0
    total_turnover = 0.0

    gross_returns: list[float] = []
    net_returns: list[float] = []
    total_exec_cost = 0.0
    total_borrow_cost = 0.0

    equity = 1.0
    peak_equity = 1.0
    max_drawdown = 0.0

    for t in range(split, n):
        # 3a. Realize PnL from position held from t-1 -> t
        bar_gross = 0.0
        bar_borrow = 0.0
        if pos != 0.0:
            bars_in_market += 1
            beta_prev = causal_betas[t - 1]
            notional_y = abs(yv[t - 1])
            notional_x = abs(beta_prev * xv[t - 1])
            gross_notional = max(notional_y + notional_x, 1e-9)
            spread_pnl = (yv[t] - yv[t - 1]) - beta_prev * (xv[t] - xv[t - 1])
            bar_gross = pos * (spread_pnl / gross_notional)

            # Short-leg borrow fee scaled by short leg's share of gross notional
            if pos > 0.0:
                short_frac = (notional_x / gross_notional) if beta_prev >= 0.0 else 0.0
            else:
                short_frac = (notional_y / gross_notional) if beta_prev >= 0.0 else 1.0
            bar_borrow = short_frac * borrow_rate_per_bar

        # 3b. Evaluate causal signal & breakdown circuit breaker at bar t
        z_t = causal_z[t]
        target_pos = pos

        if not breakdown_halted:
            # Check 1: Extreme z-score stop-loss
            if abs(z_t) >= cfg.stop_loss_z:
                breakdown_halted = True
                breakdown_reason = f"z_stop_loss(|z|={abs(z_t):.2f}>={cfg.stop_loss_z:.2f})"
                breakdown_bar = t - split
                stop_loss_triggers += 1
                target_pos = 0.0
            else:
                # Check 2: Causal rolling ADF breakdown check every 5 OOS bars
                if (
                    t >= cfg.adf_rolling_window
                    and ((t - split) % 5 == 0)
                ):
                    window_spread = causal_spreads[t - cfg.adf_rolling_window + 1 : t + 1]
                    roll_adf = augmented_dickey_fuller_test(window_spread, lag_order=p, n_vars=2)
                    if roll_adf["adf_stat"] > cfg.breakdown_adf_threshold:
                        rolling_adf_breaches += 1
                        consecutive_adf_breaches += 1
                    else:
                        consecutive_adf_breaches = 0

                    if consecutive_adf_breaches >= 2 and abs(z_t) > cfg.entry_z:
                        breakdown_halted = True
                        breakdown_reason = (
                            f"rolling_adf_breakdown(adf={roll_adf['adf_stat']:.2f}"
                            f">{cfg.breakdown_adf_threshold:.2f})"
                        )
                        breakdown_bar = t - split
                        stop_loss_triggers += 1
                        target_pos = 0.0

        if not breakdown_halted:
            if pos == 0.0:
                if z_t <= -cfg.entry_z:
                    target_pos = 1.0  # Spread cheap -> long spread
                elif z_t >= cfg.entry_z:
                    target_pos = -1.0  # Spread rich -> short spread
            elif pos > 0.0:
                if z_t >= -cfg.exit_z:
                    target_pos = 0.0
            elif pos < 0.0:
                if z_t <= cfg.exit_z:
                    target_pos = 0.0

        # Force flat on final bar to realize full round-trip costs cleanly
        if t == n - 1:
            target_pos = 0.0

        turnover = abs(target_pos - pos)
        bar_exec = turnover * exec_cost_rate
        if turnover > 0.0:
            n_trades += 1
            total_turnover += turnover

        bar_net = bar_gross - bar_exec - bar_borrow
        gross_returns.append(bar_gross)
        net_returns.append(bar_net)
        total_exec_cost += bar_exec
        total_borrow_cost += bar_borrow

        equity *= max(1e-6, 1.0 + bar_net)
        if equity > peak_equity:
            peak_equity = equity
        dd = (peak_equity - equity) / peak_equity
        if dd > max_drawdown:
            max_drawdown = dd

        pos = target_pos

    gross_pnl_sum = sum(gross_returns)
    net_pnl_sum = sum(net_returns)
    net_total_return = equity - 1.0
    gross_equity = 1.0
    for gr in gross_returns:
        gross_equity *= max(1e-6, 1.0 + gr)
    gross_total_return = gross_equity - 1.0

    mean_net, std_net = _mean_and_std(net_returns, ddof=1)
    mean_gross, std_gross = _mean_and_std(gross_returns, ddof=1)
    ann_factor = math.sqrt(cfg.periods_per_year)
    net_sharpe = (mean_net / std_net) * ann_factor if std_net > 1e-12 else 0.0
    gross_sharpe = (mean_gross / std_gross) * ann_factor if std_gross > 1e-12 else 0.0

    # Post-hoc OOS cointegration audit on actual OOS price residuals
    # (never used inside trading decisions; avoids testing whitened 1-step Kalman innovations)
    oos_adf = engle_granger_cointegration_test(yv[split:], xv[split:], lag_order=p)

    return {
        "train_bars": split,
        "oos_bars": n - split,
        "use_kalman": bool(use_kalman),
        "in_sample_eg": {
            "alpha": eg_is["alpha"],
            "beta": eg_is["beta"],
            "r_squared": eg_is["r_squared"],
            "adf_stat": eg_is["adf_stat"],
            "critical_value_5pct": eg_is["critical_value_5pct"],
            "is_cointegrated": eg_is["is_cointegrated"],
            "rejection_level": eg_is["rejection_level"],
        },
        "oos_spread_adf": {
            "adf_stat": oos_adf["adf_stat"],
            "critical_value_5pct": oos_adf["critical_value_5pct"],
            "is_stationary": oos_adf["is_cointegrated"],
            "rejection_level": oos_adf["rejection_level"],
        },
        "in_sample_ou": {
            "is_mean_reverting": ou_is["is_mean_reverting"],
            "half_life": ou_is["half_life"],
            "theta": ou_is["theta"],
            "phi": ou_is["phi"],
        },
        "gross_pnl_sum": gross_pnl_sum,
        "net_pnl_sum": net_pnl_sum,
        "gross_total_return": gross_total_return,
        "net_total_return": net_total_return,
        "gross_sharpe": gross_sharpe,
        "net_sharpe": net_sharpe,
        "max_drawdown": max_drawdown,
        "total_exec_cost": total_exec_cost,
        "total_borrow_cost": total_borrow_cost,
        "total_cost_drag": total_exec_cost + total_borrow_cost,
        "n_trades": n_trades,
        "bars_in_market": bars_in_market,
        "total_turnover": total_turnover,
        "stop_loss_triggers": stop_loss_triggers,
        "rolling_adf_breaches": rolling_adf_breaches,
        "breakdown_halted": breakdown_halted,
        "breakdown_reason": breakdown_reason,
        "breakdown_bar": breakdown_bar,
    }


# ---------------------------------------------------------------------------
# 5. Pair Universe Generators, Candidate Promotion Gate & Microstructure Proofs
# ---------------------------------------------------------------------------


def _generate_gbm_price_series(
    *,
    n_bars: int,
    start_price: float = 100.0,
    drift: float = 0.0002,
    vol: float = 0.012,
    seed: int = 2026,
) -> list[float]:
    """Generate a positive geometric Brownian motion price series."""
    rng = random.Random(seed)
    prices = [start_price]
    for _ in range(1, n_bars):
        ret = drift + vol * rng.gauss(0.0, 1.0)
        prices.append(prices[-1] * math.exp(ret))
    return prices


def build_pair_universe(*, n_bars: int = 500, seed: int = 2026) -> list[dict[str, Any]]:
    """Construct deterministic universe of 3 genuine cointegrated pairs and 3 decoy controls."""
    n = _validate_int(n_bars, "n_bars", min_value=120)
    seed_i = _validate_int(seed, "seed")
    split = n // 2

    pairs: list[dict[str, Any]] = []

    # 1. Genuine static cointegrated pair (OU half-life = 4.5 bars)
    x1 = _generate_gbm_price_series(n_bars=n, start_price=100.0, vol=0.012, seed=seed_i + 11)
    s1 = simulate_ou_process(n_bars=n, half_life=4.5, mu=0.0, sigma=3.5, seed=seed_i + 12)
    y1 = [5.0 + 1.25 * x1[t] + s1[t] for t in range(n)]
    pairs.append(
        {
            "pair_id": "coint_static_pair",
            "category": "cointegrated",
            "expected_promoted": True,
            "use_kalman": True,
            "y": y1,
            "x": x1,
            "description": "Static cointegrated pair (beta=1.25, OU half-life=4.5 bars).",
        }
    )

    # 2. Genuine drifting-hedge cointegrated pair (Kalman-tracked beta drift OOS)
    x2 = _generate_gbm_price_series(n_bars=n, start_price=95.0, vol=0.011, seed=seed_i + 21)
    s2 = simulate_ou_process(n_bars=n, half_life=4.5, mu=0.0, sigma=3.4, seed=seed_i + 22)
    y2: list[float] = []
    for t in range(n):
        if t < split:
            beta_t = 1.15
        else:
            beta_t = 1.15 + 0.06 * ((t - split) / max(1, n - split))
        y2.append(4.0 + beta_t * x2[t] + s2[t])
    pairs.append(
        {
            "pair_id": "coint_drifting_hedge_pair",
            "category": "cointegrated",
            "expected_promoted": True,
            "use_kalman": True,
            "y": y2,
            "x": x2,
            "description": "Drifting hedge-ratio cointegrated pair tracked by Kalman filter.",
        }
    )

    # 3. Genuine fast-OU cointegrated pair (OU half-life = 3.5 bars)
    x3 = _generate_gbm_price_series(n_bars=n, start_price=110.0, vol=0.010, seed=seed_i + 31)
    s3 = simulate_ou_process(n_bars=n, half_life=3.5, mu=0.0, sigma=3.2, seed=seed_i + 32)
    y3 = [2.0 + 0.90 * x3[t] + s3[t] for t in range(n)]
    pairs.append(
        {
            "pair_id": "coint_fast_ou_pair",
            "category": "cointegrated",
            "expected_promoted": True,
            "use_kalman": True,
            "y": y3,
            "x": x3,
            "description": "Fast mean-reverting cointegrated pair (beta=0.90, OU half-life=3.5 bars).",
        }
    )

    # 4. Decoy 1: Independent random walks (spurious correlation trap)
    x4 = _generate_gbm_price_series(n_bars=n, start_price=100.0, drift=0.0003, vol=0.014, seed=seed_i + 41)
    y4 = _generate_gbm_price_series(n_bars=n, start_price=105.0, drift=-0.0002, vol=0.014, seed=seed_i + 42)
    pairs.append(
        {
            "pair_id": "decoy_independent_random_walks",
            "category": "decoy",
            "expected_promoted": False,
            "use_kalman": True,
            "y": y4,
            "x": x4,
            "description": "Two independent random walks (spurious regression decoy).",
        }
    )

    # 5. Decoy 2: OOS structural-break pair (strongly cointegrated IS, permanent regime break OOS)
    x5 = _generate_gbm_price_series(n_bars=n, start_price=100.0, vol=0.011, seed=seed_i + 51)
    s5_is = simulate_ou_process(n_bars=split, half_life=4.5, mu=0.0, sigma=2.2, seed=seed_i + 52)
    rng5 = random.Random(seed_i + 53)
    y5: list[float] = []
    shock = 0.0
    for t in range(n):
        if t < split:
            y5.append(3.0 + 1.20 * x5[t] + s5_is[t])
        else:
            # Permanent structural break: sudden jump + persistent diverging drift
            if t == split + 10:
                shock += 16.0
            shock += 0.45 + 1.2 * rng5.gauss(0.0, 1.0)
            y5.append(3.0 + 1.20 * x5[t] + shock)
    pairs.append(
        {
            "pair_id": "decoy_structural_break_pair",
            "category": "decoy",
            "expected_promoted": False,
            "use_kalman": False,
            "y": y5,
            "x": x5,
            "description": "Cointegrated in-sample then suffers permanent OOS structural break.",
        }
    )

    # 6. Decoy 3: Diverging unit-root spread pair (non-stationary random walk residual)
    x6 = _generate_gbm_price_series(n_bars=n, start_price=100.0, vol=0.012, seed=seed_i + 61)
    rng6 = random.Random(seed_i + 62)
    rw_spread = 0.0
    y6: list[float] = []
    for t in range(n):
        rw_spread += 0.12 + 1.6 * rng6.gauss(0.0, 1.0)
        y6.append(3.0 + 1.15 * x6[t] + rw_spread)
    pairs.append(
        {
            "pair_id": "decoy_diverging_unit_root_pair",
            "category": "decoy",
            "expected_promoted": False,
            "use_kalman": True,
            "y": y6,
            "x": x6,
            "description": "Unit-root diverging spread with positive drift (non-cointegrated decoy).",
        }
    )

    return pairs


def evaluate_pair_candidate(
    pair_spec: dict[str, Any],
    *,
    cost_model: StatArbCostModel,
    train_ratio: float = 0.5,
    min_half_life: float = 1.5,
    max_half_life: float = 40.0,
    min_oos_sharpe: float = 0.25,
) -> dict[str, Any]:
    """Run full cointegration, OU half-life, and OOS backtest admission gate on a pair."""
    bt = run_stat_arb_oos_backtest(
        pair_spec["y"],
        pair_spec["x"],
        cost_model=cost_model,
        train_ratio=train_ratio,
        use_kalman=bool(pair_spec.get("use_kalman", True)),
    )
    eg_is = bt["in_sample_eg"]
    ou_is = bt["in_sample_ou"]

    adf_passed = bool(eg_is["is_cointegrated"])
    oos_adf_passed = bool(bt["oos_spread_adf"]["is_stationary"])
    hl = ou_is["half_life"]
    ou_tradable = bool(
        ou_is["is_mean_reverting"]
        and hl is not None
        and min_half_life <= hl <= max_half_life
    )
    no_breakdown = not bool(bt["breakdown_halted"])
    oos_profitable = bool(
        bt["net_total_return"] > 0.0
        and bt["net_sharpe"] >= min_oos_sharpe
        and bt["n_trades"] >= 2
    )

    promoted = bool(adf_passed and oos_adf_passed and ou_tradable and no_breakdown and oos_profitable)
    rejection_reasons: list[str] = []
    if not adf_passed:
        rejection_reasons.append("failed_in_sample_adf")
    if not oos_adf_passed:
        rejection_reasons.append("failed_oos_spread_stationarity")
    if not ou_tradable:
        rejection_reasons.append("untradable_or_non_mean_reverting_ou_half_life")
    if not no_breakdown:
        rejection_reasons.append("cointegration_breakdown_stop_loss_triggered")
    if not oos_profitable:
        rejection_reasons.append("insufficient_net_oos_return_or_sharpe")

    return {
        "pair_id": pair_spec["pair_id"],
        "category": pair_spec["category"],
        "description": pair_spec["description"],
        "promoted": promoted,
        "rejection_reasons": rejection_reasons,
        "gate_checks": {
            "in_sample_adf_passed": adf_passed,
            "oos_spread_adf_passed": oos_adf_passed,
            "ou_half_life_tradable": ou_tradable,
            "oos_no_breakdown": no_breakdown,
            "oos_net_profitable": oos_profitable,
        },
        "in_sample_eg": eg_is,
        "oos_spread_adf": bt["oos_spread_adf"],
        "in_sample_ou": ou_is,
        "oos_backtest": {
            "train_bars": bt["train_bars"],
            "oos_bars": bt["oos_bars"],
            "use_kalman": bt["use_kalman"],
            "gross_pnl_sum": bt["gross_pnl_sum"],
            "net_pnl_sum": bt["net_pnl_sum"],
            "gross_total_return": bt["gross_total_return"],
            "net_total_return": bt["net_total_return"],
            "gross_sharpe": bt["gross_sharpe"],
            "net_sharpe": bt["net_sharpe"],
            "max_drawdown": bt["max_drawdown"],
            "total_exec_cost": bt["total_exec_cost"],
            "total_borrow_cost": bt["total_borrow_cost"],
            "total_cost_drag": bt["total_cost_drag"],
            "n_trades": bt["n_trades"],
            "bars_in_market": bt["bars_in_market"],
            "total_turnover": bt["total_turnover"],
            "stop_loss_triggers": bt["stop_loss_triggers"],
            "rolling_adf_breaches": bt["rolling_adf_breaches"],
            "breakdown_halted": bt["breakdown_halted"],
            "breakdown_reason": bt["breakdown_reason"],
            "breakdown_bar": bt["breakdown_bar"],
        },
    }


def verify_cost_monotonicity(
    y: Sequence[float],
    x: Sequence[float],
    *,
    base_cost_model: StatArbCostModel | None = None,
    train_ratio: float = 0.5,
) -> dict[str, Any]:
    """Verify higher borrow fees and higher latency slippage monotonically reduce net PnL."""
    base = base_cost_model if base_cost_model is not None else StatArbCostModel()

    borrow_grid = [0.0, 150.0, 600.0]
    borrow_net_pnls: list[float] = []
    for bps in borrow_grid:
        cm = StatArbCostModel(
            spread_bps=base.spread_bps,
            latency_slippage_bps=base.latency_slippage_bps,
            commission_bps=base.commission_bps,
            borrow_bps_annual=bps,
            entry_z=base.entry_z,
            exit_z=base.exit_z,
            stop_loss_z=base.stop_loss_z,
            breakdown_adf_threshold=base.breakdown_adf_threshold,
            z_lookback=base.z_lookback,
            adf_rolling_window=base.adf_rolling_window,
            periods_per_year=base.periods_per_year,
        )
        bt = run_stat_arb_oos_backtest(y, x, cost_model=cm, train_ratio=train_ratio, use_kalman=True)
        borrow_net_pnls.append(bt["net_pnl_sum"])

    latency_grid = [0.0, 2.0, 10.0]
    latency_net_pnls: list[float] = []
    for bps in latency_grid:
        cm = StatArbCostModel(
            spread_bps=base.spread_bps,
            latency_slippage_bps=bps,
            commission_bps=base.commission_bps,
            borrow_bps_annual=base.borrow_bps_annual,
            entry_z=base.entry_z,
            exit_z=base.exit_z,
            stop_loss_z=base.stop_loss_z,
            breakdown_adf_threshold=base.breakdown_adf_threshold,
            z_lookback=base.z_lookback,
            adf_rolling_window=base.adf_rolling_window,
            periods_per_year=base.periods_per_year,
        )
        bt = run_stat_arb_oos_backtest(y, x, cost_model=cm, train_ratio=train_ratio, use_kalman=True)
        latency_net_pnls.append(bt["net_pnl_sum"])

    borrow_strictly_decreasing = all(
        borrow_net_pnls[i] > borrow_net_pnls[i + 1] for i in range(len(borrow_net_pnls) - 1)
    )
    latency_strictly_decreasing = all(
        latency_net_pnls[i] > latency_net_pnls[i + 1] for i in range(len(latency_net_pnls) - 1)
    )

    return {
        "borrow_bps_grid": borrow_grid,
        "borrow_net_pnl_sums": borrow_net_pnls,
        "borrow_monotonic_decreasing": borrow_strictly_decreasing,
        "latency_slippage_bps_grid": latency_grid,
        "latency_net_pnl_sums": latency_net_pnls,
        "latency_monotonic_decreasing": latency_strictly_decreasing,
        "passed": bool(borrow_strictly_decreasing and latency_strictly_decreasing),
    }


# ---------------------------------------------------------------------------
# 6. Zero-Arg Investing OS Export & CLI
# ---------------------------------------------------------------------------


def export_stat_arb_cointegration_for_investing_os(
    *,
    seed: int = 2026,
    n_bars: int = 600,
    train_ratio: float = 0.5,
    cost_model: StatArbCostModel | None = None,
) -> dict[str, Any]:
    """Run the full Stat-Arb & Cointegration Microstructure Lab and export for ``investments``.

    Zero-argument callable (all parameters have deterministic defaults), strictly
    isolated from global ``random`` state, offline-only, and fast (< 1s).
    """
    seed_i = _validate_int(seed, "seed")
    bars_i = _validate_int(n_bars, "n_bars", min_value=120)
    tr_f = _validate_float(train_ratio, "train_ratio", allow_zero=False, allow_negative=False)
    if not (0.2 <= tr_f <= 0.8):
        raise ValueError(f"train_ratio must be in [0.2, 0.8] (got {tr_f}).")
    cfg = cost_model if cost_model is not None else StatArbCostModel()
    if not isinstance(cfg, StatArbCostModel):
        raise ValueError("cost_model must be a StatArbCostModel instance.")

    universe = build_pair_universe(n_bars=bars_i, seed=seed_i)
    evaluations = [
        evaluate_pair_candidate(pair, cost_model=cfg, train_ratio=tr_f)
        for pair in universe
    ]

    cointegrated_evals = [e for e in evaluations if e["category"] == "cointegrated"]
    decoy_evals = [e for e in evaluations if e["category"] == "decoy"]

    coint_adf_ok = bool(
        cointegrated_evals
        and all(e["gate_checks"]["in_sample_adf_passed"] for e in cointegrated_evals)
    )
    coint_profitable_ok = bool(
        cointegrated_evals
        and all(
            e["promoted"]
            and e["oos_backtest"]["net_total_return"] > 0.0
            and e["oos_backtest"]["net_sharpe"] > 0.0
            for e in cointegrated_evals
        )
    )

    decoys_tested = len(decoy_evals)
    decoys_rejected = sum(1 for e in decoy_evals if not e["promoted"])
    decoy_rejection_rate = decoys_rejected / decoys_tested if decoys_tested > 0 else 0.0

    # Verify breakdown stop-loss specifically triggered on structural-break decoy
    break_eval = next(
        (e for e in decoy_evals if e["pair_id"] == "decoy_structural_break_pair"),
        None,
    )
    breakdown_stop_loss_ok = bool(
        break_eval is not None
        and break_eval["oos_backtest"]["breakdown_halted"]
        and break_eval["oos_backtest"]["stop_loss_triggers"] >= 1
        and not break_eval["promoted"]
    )

    # Verify OU half-life recovery across multiple true half-lives
    ou_recovery = verify_ou_half_life_recovery(
        true_half_lives=(5.0, 10.0, 20.0),
        n_bars=8000,
        seed=seed_i,
    )

    # Verify Kalman filter dynamic hedge tracking (static + drifting beta)
    kalman_tracking = verify_kalman_hedge_tracking(n_bars=400, seed=seed_i)

    # Verify strict microstructure cost monotonicity (borrow fees & latency slippage)
    static_pair = universe[0]
    cost_monotonicity = verify_cost_monotonicity(
        static_pair["y"],
        static_pair["x"],
        base_cost_model=cfg,
        train_ratio=tr_f,
    )

    all_gates_passed = bool(
        coint_adf_ok
        and coint_profitable_ok
        and decoys_tested >= 3
        and decoys_rejected == decoys_tested
        and ou_recovery["passed"]
        and kalman_tracking["passed"]
        and breakdown_stop_loss_ok
        and cost_monotonicity["passed"]
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "source_repo": SOURCE_REPO,
        "target_entrypoint": TARGET_ENTRYPOINT,
        "config": {
            "seed": seed_i,
            "n_bars": bars_i,
            "train_ratio": tr_f,
            "cost_model": cfg.to_dict(),
        },
        "cointegrated_pairs": cointegrated_evals,
        "decoy_controls": decoy_evals,
        "ou_half_life_recovery": ou_recovery,
        "kalman_hedge_tracking": kalman_tracking,
        "cost_monotonicity": cost_monotonicity,
        "gate_summary": {
            "cointegrated_pairs_passed_adf": coint_adf_ok,
            "cointegrated_pairs_profitable_oos_net": coint_profitable_ok,
            "decoys_tested": decoys_tested,
            "decoys_rejected": decoys_rejected,
            "decoy_rejection_rate": decoy_rejection_rate,
            "ou_half_life_recovery_passed": bool(ou_recovery["passed"]),
            "kalman_hedge_tracking_passed": bool(kalman_tracking["passed"]),
            "breakdown_stop_loss_verified": breakdown_stop_loss_ok,
            "cost_monotonicity_verified": bool(cost_monotonicity["passed"]),
            "all_gates_passed": all_gates_passed,
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Stat-Arb & Cointegration Microstructure Lab "
            "(Engle-Granger/ADF, OU Half-Life, Kalman Hedge Ratio, Causal OOS Backtest)."
        )
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic base PRNG seed.")
    parser.add_argument("--bars", type=int, default=600, help="Number of bars per synthetic pair.")
    parser.add_argument("--output", type=str, default=None, help="Optional file path to write JSON payload.")
    parser.add_argument("--compact", action="store_true", help="Emit compact single-line JSON.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    payload = export_stat_arb_cointegration_for_investing_os(
        seed=args.seed,
        n_bars=args.bars,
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
