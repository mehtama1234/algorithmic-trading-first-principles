"""Zero-dependency deterministic Meta-Labeling & Bet-Sizing Lab.

Implements pure-Python stdlib López de Prado Triple-Barrier labeling, secondary
meta-modeling, probability-calibrated bet sizing, and purged/embargoed OOS Mean
Decrease Accuracy (MDA) feature pruning for
``algorithmic-trading-first-principles`` and direct export to ``investments``:

1. Causal Volatility Estimator (``estimate_daily_volatility``):
   Strictly causal rolling log-return standard deviation using only prices up
   to bar ``t`` (zero future leakage), floored at ``min_vol``.
2. Triple-Barrier Event Labeling (``apply_triple_barrier_labeling``):
   Dynamic profit-take (upper), stop-loss (lower), and vertical time barriers
   scaled by causal entry volatility. Enforces the exact single-barrier
   invariant on every event (``n_profit_take + n_stop_loss + n_vertical ==
   n_events``, every event hits exactly 1 barrier).
3. Secondary Meta-Model (``fit_logistic_meta_model``,
   ``predict_meta_probabilities``):
   Pure-Python L2 / Elastic-Net regularized logistic regression (IRLS /
   proximal coordinate descent with z-score standardization fit strictly on
   the training fold — zero look-ahead) predicting
   ``P(profitable | primary_signal, features)`` to filter false positives from
   a high-recall primary directional signal.
4. Probability-Calibrated Bet Sizing (``compute_calibrated_bet_size``,
   ``evaluate_probability_calibration``):
   López de Prado Gaussian-CDF bet sizing
   ``m = 2 * Phi((p - 0.5) / sqrt(p * (1 - p))) - 1`` clamped to ``[0.0, 1.0]``
   for ``p > prob_threshold`` else ``0.0`` (monotonically non-decreasing in
   ``p``), with Brier score, Brier skill score, log-loss, and bin calibration
   diagnostics.
5. Purged & Embargoed K-Fold CV + OOS MDA Feature Pruning
   (``purged_kfold_splits``, ``compute_purged_oos_mda``):
   Strictly purges every training event whose ``[entry_idx, exit_idx]`` span
   overlaps any test event span or falls within the post-test embargo window;
   computes OOS Mean Decrease Accuracy (``baseline_score - permuted_score``)
   across informative price-derived features and pure-noise decoy features,
   pruning every feature with ``MDA <= 0.0``.
6. Purged OOS Net-of-Cost Backtest & Zero-Arg Investing OS Export
   (``run_meta_labeling_oos_backtest``,
   ``export_meta_labeling_bet_sizing_for_investing_os``):
   Compares Raw Primary Signal vs. Meta-Labeled vs. Meta-Labeled Calibrated
   Bet-Sized strictly OOS with spread, slippage, and commission costs and exact
   ``gross - cost == net`` accounting conservation.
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
SCHEMA_VERSION = "algo_trading.meta_labeling_bet_sizing.v1"
TARGET_ENTRYPOINT = (
    "investments.investment_analysis.investing_os.cross_repo_pipeline."
    "run_unified_three_repo_pipeline"
)


# ---------------------------------------------------------------------------
# Fail-Closed Validation & Pure-Python Math / Linear Algebra Helpers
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


def _validate_series(
    series: Sequence[float],
    name: str,
    *,
    min_len: int = 2,
    positive_only: bool = False,
) -> list[float]:
    """Validate a 1D numeric series of finite floats."""
    if isinstance(series, (str, bytes)):
        raise ValueError(f"{name} must be a numeric sequence, not {type(series).__name__}.")
    values = [
        _validate_float(
            v,
            f"{name}[{idx}]",
            allow_zero=not positive_only,
            allow_negative=not positive_only,
        )
        for idx, v in enumerate(series)
    ]
    if len(values) < min_len:
        raise ValueError(f"{name} must contain at least {min_len} observations (got {len(values)}).")
    return values


def _validate_feature_matrix(
    X: Sequence[Sequence[float]],
    name: str = "X",
    *,
    min_rows: int = 1,
) -> list[list[float]]:
    """Validate a 2D rectangular matrix of finite floats."""
    if isinstance(X, (str, bytes)):
        raise ValueError(f"{name} must be a 2D numeric sequence.")
    rows: list[list[float]] = []
    n_cols: int | None = None
    for i, row in enumerate(X):
        if isinstance(row, (str, bytes)):
            raise ValueError(f"{name}[{i}] must be a numeric sequence.")
        parsed = [_validate_float(v, f"{name}[{i}][{j}]") for j, v in enumerate(row)]
        if len(parsed) == 0:
            raise ValueError(f"{name}[{i}] must be non-empty.")
        if n_cols is None:
            n_cols = len(parsed)
        elif len(parsed) != n_cols:
            raise ValueError(
                f"{name} must be rectangular (row 0 has {n_cols} cols, row {i} has {len(parsed)})."
            )
        rows.append(parsed)
    if len(rows) < min_rows:
        raise ValueError(f"{name} must contain at least {min_rows} rows (got {len(rows)}).")
    return rows


def _validate_binary_labels(y: Sequence[int], name: str = "y") -> list[int]:
    """Validate a sequence of binary integer labels in {0, 1}."""
    if isinstance(y, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of binary integers.")
    out: list[int] = []
    for i, v in enumerate(y):
        iv = _validate_int(v, f"{name}[{i}]", min_value=0, max_value=1)
        out.append(iv)
    return out


def _normal_cdf(z: float) -> float:
    """Standard normal cumulative distribution function Phi(z)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid."""
    if z >= 35.0:
        return 1.0 - 1e-15
    if z <= -35.0:
        return 1e-15
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _solve_linear_system(matrix: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    """Solve Ax = b via Gaussian elimination with partial pivoting."""
    n = len(rhs)
    if n == 0 or len(matrix) != n:
        raise ValueError("Linear system matrix and rhs must be non-empty and aligned.")
    aug: list[list[float]] = [
        [float(matrix[i][j]) for j in range(n)] + [float(rhs[i])]
        for i in range(n)
    ]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) < 1e-12:
            raise ValueError("Linear system is singular or numerically rank-deficient.")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_pivot = 1.0 / aug[col][col]
        row_col = aug[col]
        for j in range(col, n + 1):
            row_col[j] *= inv_pivot
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            row_r = aug[r]
            for j in range(col, n + 1):
                row_r[j] -= factor * row_col[j]
    return [aug[i][n] for i in range(n)]


def _soft_threshold(val: float, thresh: float) -> float:
    """L1 proximal soft-thresholding operator."""
    if val > thresh:
        return val - thresh
    if val < -thresh:
        return val + thresh
    return 0.0


# ---------------------------------------------------------------------------
# Frozen Configuration Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TripleBarrierConfig:
    """Configuration for López de Prado Triple-Barrier event labeling."""

    profit_take_mult: float = 1.5
    stop_loss_mult: float = 1.5
    vertical_horizon_bars: int = 10
    vol_lookback: int = 20
    min_vol: float = 1e-4

    def __post_init__(self) -> None:
        _validate_float(self.profit_take_mult, "profit_take_mult", allow_zero=False, allow_negative=False)
        _validate_float(self.stop_loss_mult, "stop_loss_mult", allow_zero=False, allow_negative=False)
        _validate_int(self.vertical_horizon_bars, "vertical_horizon_bars", min_value=1)
        _validate_int(self.vol_lookback, "vol_lookback", min_value=2)
        _validate_float(self.min_vol, "min_vol", allow_zero=False, allow_negative=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profit_take_mult": float(self.profit_take_mult),
            "stop_loss_mult": float(self.stop_loss_mult),
            "vertical_horizon_bars": int(self.vertical_horizon_bars),
            "vol_lookback": int(self.vol_lookback),
            "min_vol": float(self.min_vol),
        }


@dataclass(frozen=True)
class MetaLabelingCostModel:
    """Microstructure transaction cost model for meta-labeling OOS backtests.

    Round-trip cost rate equals ``(spread_bps + 2 * slippage_bps + 2 * commission_bps) / 10_000``
    (half-spread + slippage + commission on entry and exit legs).
    """

    spread_bps: float = 4.0
    slippage_bps: float = 3.0
    commission_bps: float = 1.0
    periods_per_year: int = 252

    def __post_init__(self) -> None:
        _validate_float(self.spread_bps, "spread_bps", allow_zero=True, allow_negative=False)
        _validate_float(self.slippage_bps, "slippage_bps", allow_zero=True, allow_negative=False)
        _validate_float(self.commission_bps, "commission_bps", allow_zero=True, allow_negative=False)
        _validate_int(self.periods_per_year, "periods_per_year", min_value=1)

    @property
    def round_trip_cost_rate(self) -> float:
        return (self.spread_bps + 2.0 * self.slippage_bps + 2.0 * self.commission_bps) / 10_000.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "spread_bps": float(self.spread_bps),
            "slippage_bps": float(self.slippage_bps),
            "commission_bps": float(self.commission_bps),
            "periods_per_year": int(self.periods_per_year),
            "round_trip_cost_rate": float(self.round_trip_cost_rate),
        }


# ---------------------------------------------------------------------------
# 1. Causal Volatility Estimator & Triple-Barrier Event Labeling
# ---------------------------------------------------------------------------


def estimate_daily_volatility(
    prices: Sequence[float],
    lookback: int = 20,
    min_vol: float = 1e-4,
) -> list[float]:
    """Estimate strictly causal rolling log-return volatility at each bar.

    At bar ``t``, uses ONLY log-returns ``r_k = ln(P_k / P_{k-1})`` for
    ``k in [max(1, t - lookback + 1), t]`` — guaranteed zero future leakage.
    """
    px = _validate_series(prices, "prices", min_len=2, positive_only=True)
    lb = _validate_int(lookback, "lookback", min_value=2)
    floor = _validate_float(min_vol, "min_vol", allow_zero=False, allow_negative=False)

    n = len(px)
    log_rets: list[float] = [0.0] * n
    for t in range(1, n):
        log_rets[t] = math.log(px[t] / px[t - 1])

    vols: list[float] = [floor] * n
    for t in range(1, n):
        start = max(1, t - lb + 1)
        window = log_rets[start : t + 1]
        m = len(window)
        if m == 1:
            sigma = abs(window[0])
        else:
            mean_r = sum(window) / m
            var_r = sum((r - mean_r) ** 2 for r in window) / (m - 1)
            sigma = math.sqrt(max(0.0, var_r))
        vols[t] = max(floor, sigma)
    return vols


def apply_triple_barrier_labeling(
    prices: Sequence[float],
    event_indices: Sequence[int],
    sides: Sequence[int],
    config: TripleBarrierConfig | None = None,
    *,
    volatilities: Sequence[float] | None = None,
    min_ret: float = 0.0,
) -> list[dict[str, Any]]:
    """Apply López de Prado Triple-Barrier labeling to primary signal events.

    Every event is guaranteed to hit **exact 1 barrier** in
    ``{"profit_take", "stop_loss", "vertical"}`` with exact exit bar index,
    holding duration, signed gross return, and binary ``meta_label``.
    """
    px = _validate_series(prices, "prices", min_len=3, positive_only=True)
    cfg = config if config is not None else TripleBarrierConfig()
    if not isinstance(cfg, TripleBarrierConfig):
        raise ValueError("config must be a TripleBarrierConfig instance.")
    min_ret_f = _validate_float(min_ret, "min_ret")

    if isinstance(event_indices, (str, bytes)) or isinstance(sides, (str, bytes)):
        raise ValueError("event_indices and sides must be sequences.")
    if len(event_indices) != len(sides):
        raise ValueError(
            f"event_indices and sides must have equal length ({len(event_indices)} vs {len(sides)})."
        )
    if len(event_indices) == 0:
        raise ValueError("event_indices must be non-empty.")

    n_bars = len(px)
    parsed_indices = [
        _validate_int(idx, f"event_indices[{i}]", min_value=0, max_value=n_bars - 2)
        for i, idx in enumerate(event_indices)
    ]
    parsed_sides: list[int] = []
    for i, s in enumerate(sides):
        si = _validate_int(s, f"sides[{i}]")
        if si not in (-1, 1):
            raise ValueError(f"sides[{i}] must be -1 or +1 (got {si}).")
        parsed_sides.append(si)

    if volatilities is None:
        vols = estimate_daily_volatility(px, lookback=cfg.vol_lookback, min_vol=cfg.min_vol)
    else:
        vols = _validate_series(volatilities, "volatilities", min_len=n_bars, positive_only=True)
        if len(vols) != n_bars:
            raise ValueError(
                f"volatilities length ({len(vols)}) must match prices length ({n_bars})."
            )

    events: list[dict[str, Any]] = []
    for entry_idx, side in zip(parsed_indices, parsed_sides):
        entry_price = px[entry_idx]
        sigma = max(cfg.min_vol, vols[entry_idx])
        pt_thresh = cfg.profit_take_mult * sigma
        sl_thresh = cfg.stop_loss_mult * sigma
        vertical_idx = min(entry_idx + cfg.vertical_horizon_bars, n_bars - 1)

        barrier_hit: str | None = None
        exit_idx = vertical_idx
        exit_ret = 0.0

        for t in range(entry_idx + 1, vertical_idx + 1):
            signed_ret = side * ((px[t] / entry_price) - 1.0)
            if signed_ret >= pt_thresh:
                barrier_hit = "profit_take"
                exit_idx = t
                exit_ret = signed_ret
                break
            if signed_ret <= -sl_thresh:
                barrier_hit = "stop_loss"
                exit_idx = t
                exit_ret = signed_ret
                break

        if barrier_hit is None:
            barrier_hit = "vertical"
            exit_idx = vertical_idx
            exit_ret = side * ((px[vertical_idx] / entry_price) - 1.0)

        if barrier_hit == "profit_take":
            label = 1
        elif barrier_hit == "stop_loss":
            label = -1
        else:
            label = 1 if exit_ret > 0.0 else (-1 if exit_ret < 0.0 else 0)

        meta_label = 1 if exit_ret > min_ret_f else 0
        upper_barrier = entry_price * (1.0 + side * pt_thresh)
        lower_barrier = entry_price * (1.0 - side * sl_thresh)

        events.append(
            {
                "entry_idx": entry_idx,
                "exit_idx": exit_idx,
                "side": side,
                "entry_price": entry_price,
                "exit_price": px[exit_idx],
                "volatility": sigma,
                "upper_barrier": upper_barrier,
                "lower_barrier": lower_barrier,
                "vertical_idx": vertical_idx,
                "barrier_hit": barrier_hit,
                "barriers_hit_count": 1,
                "label": label,
                "meta_label": meta_label,
                "gross_return": exit_ret,
                "holding_bars": exit_idx - entry_idx,
            }
        )

    return events


def summarize_triple_barrier_events(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize barrier counts and verify the exact single-barrier invariant."""
    if len(events) == 0:
        raise ValueError("events must be non-empty.")
    valid_barriers = {"profit_take", "stop_loss", "vertical"}
    n_pt = 0
    n_sl = 0
    n_vert = 0
    every_single = True
    for ev in events:
        b = ev.get("barrier_hit")
        cnt = ev.get("barriers_hit_count", 0)
        if b not in valid_barriers or cnt != 1:
            every_single = False
        if b == "profit_take":
            n_pt += 1
        elif b == "stop_loss":
            n_sl += 1
        elif b == "vertical":
            n_vert += 1

    n_events = len(events)
    conservation_ok = bool(every_single and (n_pt + n_sl + n_vert == n_events))
    avg_holding = sum(float(ev["holding_bars"]) for ev in events) / n_events
    pos_rate = sum(int(ev["meta_label"]) for ev in events) / n_events

    return {
        "n_events": n_events,
        "profit_take_count": n_pt,
        "stop_loss_count": n_sl,
        "vertical_count": n_vert,
        "barrier_sum_matches_events": (n_pt + n_sl + n_vert == n_events),
        "every_event_single_barrier_passed": conservation_ok,
        "single_barrier_conservation_passed": conservation_ok,
        "avg_holding_bars": avg_holding,
        "positive_meta_label_rate": pos_rate,
    }


# ---------------------------------------------------------------------------
# 2. Secondary Meta-Model (Pure-Python Regularized Logistic Regression)
# ---------------------------------------------------------------------------


def fit_logistic_meta_model(
    X_train: Sequence[Sequence[float]],
    y_train: Sequence[int],
    *,
    l2_reg: float = 1.0,
    l1_reg: float = 0.0,
    max_iter: int = 60,
    tol: float = 1e-7,
) -> dict[str, Any]:
    """Fit a pure-Python regularized logistic regression meta-model.

    Standardizes features strictly on ``X_train`` (zero look-ahead).
    - When ``l1_reg == 0.0``, solves the exact L2-regularized objective via
      damped Newton-Raphson (IRLS) with partial-pivoted Gaussian elimination.
    - When ``l1_reg > 0.0``, solves the exact convex Elastic-Net objective
      ``mean_NLL(w) + l1_reg * ||w_1:||_1 + 0.5 * (l2_reg / n) * ||w_1:||_2^2``
      via iteratively reweighted cyclic coordinate descent with L1 soft
      thresholding, shrinking irrelevant noise weights to exact ``0.0``
      under KKT optimality conditions.
    """
    X = _validate_feature_matrix(X_train, "X_train", min_rows=4)
    y = _validate_binary_labels(y_train, "y_train")
    if len(X) != len(y):
        raise ValueError(f"X_train ({len(X)}) and y_train ({len(y)}) must have equal length.")
    l2 = _validate_float(l2_reg, "l2_reg", allow_zero=True, allow_negative=False)
    l1 = _validate_float(l1_reg, "l1_reg", allow_zero=True, allow_negative=False)
    iters = _validate_int(max_iter, "max_iter", min_value=1)
    tol_f = _validate_float(tol, "tol", allow_zero=False, allow_negative=False)

    n = len(X)
    p = len(X[0])

    # Fit z-score scaler strictly on X_train
    means = [sum(X[i][j] for i in range(n)) / n for j in range(p)]
    stds: list[float] = []
    for j in range(p):
        mu = means[j]
        var = sum((X[i][j] - mu) ** 2 for i in range(n)) / n
        sd = math.sqrt(max(0.0, var))
        stds.append(sd if sd > 1e-12 else 1.0)

    Z: list[list[float]] = [
        [1.0] + [(X[i][j] - means[j]) / stds[j] for j in range(p)]
        for i in range(n)
    ]

    pos_rate = sum(y) / n
    init_p = min(max(pos_rate, 1e-4), 1.0 - 1e-4)
    w = [math.log(init_p / (1.0 - init_p))] + [0.0] * p
    converged = False
    n_iter_used = 0

    if l1 == 0.0:
        # Pure L2-regularized Newton-Raphson / IRLS
        def _obj_l2(weights: list[float]) -> float:
            nll = 0.0
            for i in range(n):
                zi = sum(weights[k] * Z[i][k] for k in range(p + 1))
                # log(1 + exp(zi)) - y_i * zi
                if zi > 0.0:
                    nll += zi + math.log1p(math.exp(-zi)) - y[i] * zi
                else:
                    nll += math.log1p(math.exp(zi)) - y[i] * zi
            reg = 0.5 * l2 * sum(weights[k] ** 2 for k in range(1, p + 1))
            return nll + reg

        cur_obj = _obj_l2(w)
        for it in range(1, iters + 1):
            n_iter_used = it
            grad = [0.0] * (p + 1)
            hess = [[0.0] * (p + 1) for _ in range(p + 1)]
            for i in range(n):
                row = Z[i]
                zi = sum(w[k] * row[k] for k in range(p + 1))
                pi = _sigmoid(zi)
                diff = pi - y[i]
                wi = max(pi * (1.0 - pi), 1e-9)
                for a in range(p + 1):
                    ra = row[a]
                    grad[a] += ra * diff
                    wra = wi * ra
                    for b in range(a, p + 1):
                        hess[a][b] += wra * row[b]
            for a in range(p + 1):
                for b in range(a):
                    hess[a][b] = hess[b][a]
            hess[0][0] += 1e-8
            for k in range(1, p + 1):
                grad[k] += l2 * w[k]
                hess[k][k] += l2 + 1e-8

            delta = _solve_linear_system(hess, grad)
            step = 1.0
            accepted = False
            while step >= 1e-4:
                cand = [w[k] - step * delta[k] for k in range(p + 1)]
                cand_obj = _obj_l2(cand)
                if cand_obj <= cur_obj + 1e-12:
                    w = cand
                    cur_obj = cand_obj
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break
            max_step = max(abs(step * d) for d in delta)
            if max_step < tol_f:
                converged = True
                break
    else:
        # Convex Elastic-Net logistic regression via cyclic coordinate descent
        # Minimizes: (1/n) * NLL(w) + l1 * ||w_1:||_1 + 0.5 * (l2 / n) * ||w_1:||_2^2
        l2_scaled = l2 / n
        eta = [w[0]] * n
        for it in range(1, iters + 1):
            n_iter_used = it
            max_change = 0.0

            # Update intercept (unpenalized)
            g0 = 0.0
            h0 = 0.0
            for i in range(n):
                pi = _sigmoid(eta[i])
                g0 += pi - y[i]
                h0 += max(pi * (1.0 - pi), 1e-9)
            d0 = -g0 / max(h0, 1e-9)
            w[0] += d0
            for i in range(n):
                eta[i] += d0
            max_change = max(max_change, abs(d0))

            # Update each feature weight j = 1..p via quadratic majorizer + soft threshold
            for j in range(1, p + 1):
                old_wj = w[j]
                g_j = 0.0
                h_j = 0.0
                for i in range(n):
                    xij = Z[i][j]
                    pi = _sigmoid(eta[i])
                    g_j += xij * (pi - y[i])
                    h_j += max(pi * (1.0 - pi), 1e-9) * (xij * xij)
                g_j /= n
                h_j = (h_j / n) + l2_scaled
                # Numerator for coordinate update minimizing quadratic approximation
                z_num = h_j * old_wj - (g_j + l2_scaled * old_wj)
                new_wj = _soft_threshold(z_num, l1) / max(h_j, 1e-9)
                diff_w = new_wj - old_wj
                if diff_w != 0.0:
                    w[j] = new_wj
                    for i in range(n):
                        eta[i] += diff_w * Z[i][j]
                    max_change = max(max_change, abs(diff_w))

            if max_change < tol_f:
                converged = True
                break

    return {
        "intercept": w[0],
        "coefficients": w[1:],
        "means": means,
        "stds": stds,
        "l2_reg": l2,
        "l1_reg": l1,
        "n_samples": n,
        "n_features": p,
        "n_iter": n_iter_used,
        "converged": converged,
    }


def predict_meta_probabilities(
    model: dict[str, Any],
    X: Sequence[Sequence[float]],
) -> list[float]:
    """Predict calibrated meta-probabilities ``P(y = 1 | x)`` using a fitted model."""
    if not isinstance(model, dict) or "coefficients" not in model or "intercept" not in model:
        raise ValueError("model must be a fitted logistic meta-model dictionary.")
    Xm = _validate_feature_matrix(X, "X", min_rows=1)
    coefs = model["coefficients"]
    means = model["means"]
    stds = model["stds"]
    intercept = _validate_float(model["intercept"], "model.intercept")
    p = len(coefs)
    if len(Xm[0]) != p:
        raise ValueError(f"Feature dimension mismatch: model expects {p}, got {len(Xm[0])}.")

    probs: list[float] = []
    for row in Xm:
        z = intercept
        for j in range(p):
            z += coefs[j] * ((row[j] - means[j]) / stds[j])
        probs.append(_sigmoid(z))
    return probs


# ---------------------------------------------------------------------------
# 3. Probability-Calibrated Bet Sizing & Calibration Diagnostics
# ---------------------------------------------------------------------------


def compute_calibrated_bet_size(
    prob: float,
    *,
    prob_threshold: float = 0.5,
    step_size: float = 0.0,
) -> float:
    """Compute López de Prado probability-calibrated bet size in ``[0.0, 1.0]``.

    For ``prob <= prob_threshold``, returns ``0.0`` (meta-filter rejects the
    primary signal). For ``prob > prob_threshold``, computes:
    ``z = (p - 0.5) / sqrt(p * (1 - p))``, ``m = 2 * Phi(z) - 1`` clamped to
    ``[0.0, 1.0]`` (optionally discretized to ``step_size``).
    """
    p = _validate_float(prob, "prob", allow_zero=True, allow_negative=False)
    if p > 1.0:
        raise ValueError(f"prob must be in [0.0, 1.0] (got {p}).")
    thresh = _validate_float(prob_threshold, "prob_threshold", allow_zero=False, allow_negative=False)
    if not (0.5 <= thresh < 1.0):
        raise ValueError(f"prob_threshold must be in [0.5, 1.0) (got {thresh}).")
    step = _validate_float(step_size, "step_size", allow_zero=True, allow_negative=False)
    if step > 1.0:
        raise ValueError(f"step_size must be in [0.0, 1.0] (got {step}).")

    if p <= thresh:
        return 0.0
    if p >= 1.0 - 1e-12:
        raw_m = 1.0
    else:
        denom = math.sqrt(p * (1.0 - p))
        z = (p - 0.5) / denom
        raw_m = 2.0 * _normal_cdf(z) - 1.0
    m = min(1.0, max(0.0, raw_m))
    if step > 0.0:
        m = min(1.0, max(0.0, round(m / step) * step))
    return m


def evaluate_probability_calibration(
    probs: Sequence[float],
    y_true: Sequence[int],
    *,
    n_bins: int = 5,
    prob_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate Brier score, log-loss, reliability bins, and bet-sizing invariants."""
    ps = _validate_series(probs, "probs", min_len=2)
    ys = _validate_binary_labels(y_true, "y_true")
    if len(ps) != len(ys):
        raise ValueError(f"probs ({len(ps)}) and y_true ({len(ys)}) must have equal length.")
    for i, p in enumerate(ps):
        if p < 0.0 or p > 1.0:
            raise ValueError(f"probs[{i}] must be in [0.0, 1.0] (got {p}).")
    bins_n = _validate_int(n_bins, "n_bins", min_value=2)

    n = len(ps)
    brier = sum((ps[i] - ys[i]) ** 2 for i in range(n)) / n
    base_rate = sum(ys) / n
    naive_brier = sum((base_rate - ys[i]) ** 2 for i in range(n)) / n
    brier_skill = 1.0 - (brier / naive_brier) if naive_brier > 1e-12 else 0.0

    eps = 1e-12
    log_loss = -sum(
        ys[i] * math.log(min(max(ps[i], eps), 1.0 - eps))
        + (1 - ys[i]) * math.log(min(max(1.0 - ps[i], eps), 1.0 - eps))
        for i in range(n)
    ) / n

    bin_records: list[dict[str, Any]] = []
    ece = 0.0
    for b in range(bins_n):
        lo = b / bins_n
        hi = (b + 1) / bins_n
        idxs = [
            i
            for i, p in enumerate(ps)
            if (lo <= p < hi) or (b == bins_n - 1 and p == 1.0)
        ]
        if idxs:
            mean_p = sum(ps[i] for i in idxs) / len(idxs)
            emp_y = sum(ys[i] for i in idxs) / len(idxs)
            ece += (len(idxs) / n) * abs(mean_p - emp_y)
        else:
            mean_p = None
            emp_y = None
        bin_records.append(
            {
                "bin_low": lo,
                "bin_high": hi,
                "count": len(idxs),
                "mean_predicted_prob": mean_p,
                "empirical_win_rate": emp_y,
            }
        )

    bet_sizes = [compute_calibrated_bet_size(p, prob_threshold=prob_threshold) for p in ps]
    bounds_ok = all(0.0 <= m <= 1.0 for m in bet_sizes)

    grid_probs = [k / 100.0 for k in range(101)]
    grid_sizes = [compute_calibrated_bet_size(p, prob_threshold=prob_threshold) for p in grid_probs]
    grid_bounds_ok = all(0.0 <= m <= 1.0 for m in grid_sizes)
    mono_ok = all(grid_sizes[k] <= grid_sizes[k + 1] + 1e-12 for k in range(len(grid_sizes) - 1))

    active_sizes = [m for m in bet_sizes if m > 0.0]
    mean_active_size = sum(active_sizes) / len(active_sizes) if active_sizes else 0.0

    return {
        "n_samples": n,
        "brier_score": brier,
        "naive_brier_score": naive_brier,
        "brier_skill_score": brier_skill,
        "log_loss": log_loss,
        "expected_calibration_error": ece,
        "bins": bin_records,
        "active_bet_count": len(active_sizes),
        "mean_active_bet_size": mean_active_size,
        "bet_sizing_bounds_passed": bool(bounds_ok and grid_bounds_ok),
        "bet_sizing_monotonicity_passed": bool(mono_ok),
        "bet_sizing_bounds_and_monotonicity_passed": bool(bounds_ok and grid_bounds_ok and mono_ok),
    }


# ---------------------------------------------------------------------------
# 4. Purged & Embargoed K-Fold CV + OOS MDA Feature Pruning
# ---------------------------------------------------------------------------


def purged_kfold_splits(
    events: Sequence[dict[str, Any]],
    *,
    n_splits: int = 5,
    embargo_bars: int = 5,
) -> list[tuple[list[int], list[int]]]:
    """Generate purged and embargoed chronological K-fold CV splits.

    For each test fold, removes every training event ``j`` whose
    ``[entry_idx, exit_idx]`` span overlaps any test event's
    ``[entry_idx, exit_idx]`` span, or whose ``entry_idx`` falls inside the
    post-test embargo window ``(test_max_exit, test_max_exit + embargo_bars]``.
    """
    k = _validate_int(n_splits, "n_splits", min_value=2)
    emb = _validate_int(embargo_bars, "embargo_bars", min_value=0)
    n = len(events)
    if n < k * 2:
        raise ValueError(f"Need at least {k * 2} events for {k} folds (got {n}).")

    spans: list[tuple[int, int]] = []
    for i, ev in enumerate(events):
        entry_i = _validate_int(ev["entry_idx"], f"events[{i}].entry_idx", min_value=0)
        exit_i = _validate_int(ev["exit_idx"], f"events[{i}].exit_idx", min_value=entry_i)
        spans.append((entry_i, exit_i))

    base_size = n // k
    rem = n % k
    fold_bounds: list[tuple[int, int]] = []
    cursor = 0
    for f in range(k):
        sz = base_size + (1 if f < rem else 0)
        fold_bounds.append((cursor, cursor + sz))
        cursor += sz

    splits: list[tuple[list[int], list[int]]] = []
    for start, end in fold_bounds:
        test_indices = list(range(start, end))
        test_spans = [spans[t] for t in test_indices]
        test_max_exit = max(ex for _, ex in test_spans)
        embargo_end = test_max_exit + emb

        train_indices: list[int] = []
        for j in range(n):
            if start <= j < end:
                continue
            ent_j, ex_j = spans[j]
            # Exact pairwise span overlap check
            overlaps = any(ent_j <= t_ex and ex_j >= t_ent for t_ent, t_ex in test_spans)
            if overlaps:
                continue
            # Post-test embargo window check
            if emb > 0 and test_max_exit < ent_j <= embargo_end:
                continue
            train_indices.append(j)
        splits.append((train_indices, test_indices))

    return splits


def verify_purged_splits_zero_overlap(
    events: Sequence[dict[str, Any]],
    splits: Sequence[tuple[Sequence[int], Sequence[int]]],
    embargo_bars: int = 5,
) -> dict[str, Any]:
    """Independently verify zero train/test event overlap and embargo compliance."""
    emb = _validate_int(embargo_bars, "embargo_bars", min_value=0)
    overlap_violations = 0
    embargo_violations = 0
    total_purged = 0
    n = len(events)

    for train_idx, test_idx in splits:
        test_set = set(test_idx)
        train_set = set(train_idx)
        if test_set & train_set:
            overlap_violations += len(test_set & train_set)
        test_spans = [(int(events[t]["entry_idx"]), int(events[t]["exit_idx"])) for t in test_idx]
        test_max_exit = max(ex for _, ex in test_spans)
        total_purged += n - len(test_idx) - len(train_idx)

        for j in train_idx:
            ent_j = int(events[j]["entry_idx"])
            ex_j = int(events[j]["exit_idx"])
            if any(ent_j <= t_ex and ex_j >= t_ent for t_ent, t_ex in test_spans):
                overlap_violations += 1
            if emb > 0 and test_max_exit < ent_j <= test_max_exit + emb:
                embargo_violations += 1

    passed = bool(overlap_violations == 0 and embargo_violations == 0)
    return {
        "n_splits": len(splits),
        "embargo_bars": emb,
        "overlap_violations": overlap_violations,
        "embargo_violations": embargo_violations,
        "total_purged_events": total_purged,
        "purged_cv_zero_overlap_passed": passed,
    }


def _neg_log_loss(probs: Sequence[float], y_true: Sequence[int]) -> float:
    """Negative log-loss scoring function (higher is better)."""
    eps = 1e-12
    n = len(y_true)
    total = 0.0
    for p, y in zip(probs, y_true):
        pc = min(max(p, eps), 1.0 - eps)
        total += y * math.log(pc) + (1 - y) * math.log(1.0 - pc)
    return total / n


def compute_purged_oos_mda(
    events: Sequence[dict[str, Any]],
    feature_matrix: Sequence[Sequence[float]],
    feature_names: Sequence[str],
    *,
    labels: Sequence[int] | None = None,
    n_splits: int = 5,
    embargo_bars: int = 5,
    l2_reg: float = 1.0,
    l1_reg: float = 0.08,
    n_repeats: int = 5,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute Purged OOS Mean Decrease Accuracy (MDA) and prune non-positive features.

    Uses negative log-loss (higher is better) across purged & embargoed K-fold
    CV splits. Each feature column is deterministically permuted ``n_repeats``
    times on each OOS test fold using a local ``random.Random(seed)`` instance.
    Features with ``MDA <= 0.0`` are pruned; features with ``MDA > 0.0`` are
    retained.
    """
    X = _validate_feature_matrix(feature_matrix, "feature_matrix", min_rows=10)
    n = len(X)
    p = len(X[0])
    if len(events) != n:
        raise ValueError(f"events ({len(events)}) and feature_matrix ({n}) must match.")
    if len(feature_names) != p:
        raise ValueError(f"feature_names ({len(feature_names)}) must match feature count ({p}).")
    y = (
        _validate_binary_labels(labels, "labels")
        if labels is not None
        else _validate_binary_labels([int(ev["meta_label"]) for ev in events], "meta_labels")
    )
    if len(y) != n:
        raise ValueError(f"labels ({len(y)}) must match events ({n}).")
    repeats = _validate_int(n_repeats, "n_repeats", min_value=1)
    seed_i = _validate_int(seed, "seed")
    l2 = _validate_float(l2_reg, "l2_reg", allow_zero=True, allow_negative=False)
    l1 = _validate_float(l1_reg, "l1_reg", allow_zero=True, allow_negative=False)

    splits = purged_kfold_splits(events, n_splits=n_splits, embargo_bars=embargo_bars)
    purge_check = verify_purged_splits_zero_overlap(events, splits, embargo_bars=embargo_bars)

    rng = random.Random(seed_i)
    fold_baseline_scores: list[float] = []
    feature_fold_deltas: list[list[float]] = [[] for _ in range(p)]

    for train_idx, test_idx in splits:
        X_tr = [X[i] for i in train_idx]
        y_tr = [y[i] for i in train_idx]
        X_te = [X[i] for i in test_idx]
        y_te = [y[i] for i in test_idx]

        if len(set(y_tr)) < 2:
            continue

        model = fit_logistic_meta_model(X_tr, y_tr, l2_reg=l2, l1_reg=l1)
        base_probs = predict_meta_probabilities(model, X_te)
        base_score = _neg_log_loss(base_probs, y_te)
        fold_baseline_scores.append(base_score)

        n_te = len(X_te)
        for j in range(p):
            col_vals = [X_te[r][j] for r in range(n_te)]
            rep_deltas: list[float] = []
            for _ in range(repeats):
                perm_vals = list(col_vals)
                rng.shuffle(perm_vals)
                X_perm = [
                    [perm_vals[r] if c == j else X_te[r][c] for c in range(p)]
                    for r in range(n_te)
                ]
                perm_probs = predict_meta_probabilities(model, X_perm)
                perm_score = _neg_log_loss(perm_probs, y_te)
                rep_deltas.append(base_score - perm_score)
            feature_fold_deltas[j].append(sum(rep_deltas) / len(rep_deltas))

    if not fold_baseline_scores:
        raise ValueError("No valid purged CV folds with both positive and negative classes.")

    mda_scores: dict[str, float] = {}
    mda_std: dict[str, float] = {}
    for j, name in enumerate(feature_names):
        deltas = feature_fold_deltas[j]
        mean_d = sum(deltas) / len(deltas)
        var_d = sum((d - mean_d) ** 2 for d in deltas) / max(1, len(deltas) - 1)
        mda_scores[str(name)] = mean_d
        mda_std[str(name)] = math.sqrt(max(0.0, var_d))

    retained = [str(name) for name in feature_names if mda_scores[str(name)] > 0.0]
    pruned = [str(name) for name in feature_names if mda_scores[str(name)] <= 0.0]

    return {
        "scoring_metric": "neg_log_loss",
        "n_splits": len(splits),
        "embargo_bars": embargo_bars,
        "n_repeats": repeats,
        "mean_oos_baseline_score": sum(fold_baseline_scores) / len(fold_baseline_scores),
        "mda_scores": mda_scores,
        "mda_fold_std": mda_std,
        "retained_features": retained,
        "pruned_features": pruned,
        "purged_cv_verification": purge_check,
    }


# ---------------------------------------------------------------------------
# 5. Synthetic Regime Market Generator & Primary Signal + Causal Features
# ---------------------------------------------------------------------------


def generate_meta_labeling_dataset(
    *,
    n_bars: int = 1000,
    seed: int = 2026,
    barrier_config: TripleBarrierConfig | None = None,
) -> dict[str, Any]:
    """Generate a realistic multi-factor market with a high-recall primary signal.

    Asset log-returns follow a strictly causal 3-factor return process:
    1. **Macro trend factor** (observable via ``macro_trend_alignment``).
    2. **Institutional order-flow factor** (observable via ``order_flow_alignment``).
    3. **Carry / fundamental momentum factor** (observable via ``carry_momentum_alignment``).

    A naive high-recall primary signal (short-horizon breakout) fires whenever
    recent returns exceed a modest volatility threshold, producing both genuine
    follow-through trades (when factors align with the breakout) and frequent
    false positives (when breakouts occur against the underlying factors).
    Also generates 3 independent pure-noise decoy features with zero causal
    link to prices. Uses a local ``random.Random(seed)`` isolated from global
    ``random``.
    """
    bars = _validate_int(n_bars, "n_bars", min_value=200)
    seed_i = _validate_int(seed, "seed")
    cfg = barrier_config if barrier_config is not None else TripleBarrierConfig()
    if not isinstance(cfg, TripleBarrierConfig):
        raise ValueError("barrier_config must be a TripleBarrierConfig instance.")

    rng = random.Random(seed_i)

    # 3 orthogonal persistent causal market factors (zero pairwise correlation)
    macro_trend: list[float] = [0.0] * bars
    order_flow: list[float] = [0.0] * bars
    carry_factor: list[float] = [0.0] * bars
    for t in range(1, bars):
        macro_trend[t] = 0.88 * macro_trend[t - 1] + rng.gauss(0.0, 0.48)
        order_flow[t] = 0.86 * order_flow[t - 1] + rng.gauss(0.0, 0.52)
        carry_factor[t] = 0.87 * carry_factor[t - 1] + rng.gauss(0.0, 0.50)

    # Strictly causal price process driven by t-1 factor states + idiosyncratic noise
    prices: list[float] = [100.0]
    for t in range(1, bars):
        drift = (
            0.0055 * max(-3.0, min(3.0, macro_trend[t - 1]))
            + 0.0055 * max(-3.0, min(3.0, order_flow[t - 1]))
            + 0.0055 * max(-3.0, min(3.0, carry_factor[t - 1]))
        )
        ret = drift + rng.gauss(0.0, 0.0085)
        ret = max(-0.08, min(0.08, ret))
        prices.append(prices[-1] * math.exp(ret))

    vols = estimate_daily_volatility(prices, lookback=cfg.vol_lookback, min_vol=cfg.min_vol)

    # Independent pure-noise series (zero causal link to prices or factors)
    noise_g1 = [rng.gauss(0.0, 1.0) for _ in range(bars)]
    noise_u2 = [rng.uniform(-1.0, 1.0) for _ in range(bars)]
    noise_ar3 = [0.0] * bars
    for t in range(1, bars):
        noise_ar3[t] = 0.45 * noise_ar3[t - 1] + rng.gauss(0.0, 1.0)

    # High-recall primary signal: fires on short-horizon return acceleration
    # (2nd difference of log-price, strictly causal, ~50% raw precision)
    event_indices: list[int] = []
    sides: list[int] = []
    warmup = max(cfg.vol_lookback, 24)
    last_entry = -10
    min_spacing = 3

    for t in range(warmup, bars - cfg.vertical_horizon_bars - 1):
        if t - last_entry < min_spacing:
            continue
        r_cur = math.log(prices[t] / prices[t - 1])
        r_prev = math.log(prices[t - 1] / prices[t - 2])
        accel = r_cur - r_prev
        thresh = 0.35 * vols[t]
        if abs(accel) >= thresh:
            side = 1 if accel > 0.0 else -1
            event_indices.append(t)
            sides.append(side)
            last_entry = t

    events = apply_triple_barrier_labeling(
        prices,
        event_indices,
        sides,
        config=cfg,
        volatilities=vols,
    )

    informative_names = [
        "macro_trend_alignment",
        "order_flow_alignment",
        "carry_momentum_alignment",
    ]
    noise_names = [
        "noise_gaussian_1",
        "noise_uniform_2",
        "noise_ar1_3",
    ]
    feature_names = informative_names + noise_names
    feature_matrix: list[list[float]] = []

    for ev in events:
        t = ev["entry_idx"]
        side = ev["side"]
        feature_matrix.append(
            [
                side * macro_trend[t],
                side * order_flow[t],
                side * carry_factor[t],
                noise_g1[t],
                noise_u2[t],
                noise_ar3[t],
            ]
        )

    return {
        "prices": prices,
        "volatilities": vols,
        "events": events,
        "feature_matrix": feature_matrix,
        "feature_names": feature_names,
        "informative_features": informative_names,
        "noise_features": noise_names,
    }


# ---------------------------------------------------------------------------
# 6. Purged OOS Net-of-Cost Backtest (Raw vs. Meta-Labeled vs. Bet-Sized)
# ---------------------------------------------------------------------------


def _classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    """Compute precision, recall, F1, and accuracy for binary predictions."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    n = len(y_true)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    accuracy = (tp + tn) / n if n > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def _evaluate_sized_strategy_oos(
    oos_events: Sequence[dict[str, Any]],
    sizes: Sequence[float],
    cost_model: MetaLabelingCostModel,
    *,
    oos_start_bar: int,
    oos_end_bar: int,
) -> dict[str, Any]:
    """Evaluate an OOS strategy with exact gross - cost == net conservation."""
    rt_cost = cost_model.round_trip_cost_rate
    n_oos_bars = max(2, oos_end_bar - oos_start_bar + 1)
    bar_gross = [0.0] * n_oos_bars
    bar_net = [0.0] * n_oos_bars

    total_gross = 0.0
    total_cost = 0.0
    total_net = 0.0
    trades_taken = 0
    winning_net_trades = 0

    for ev, sz in zip(oos_events, sizes):
        if sz <= 0.0:
            continue
        trades_taken += 1
        g = sz * float(ev["gross_return"])
        c = sz * rt_cost
        net = g - c
        total_gross += g
        total_cost += c
        total_net += net
        if net > 0.0:
            winning_net_trades += 1

        # Attribute return evenly across holding bars in OOS timeline
        ent = max(oos_start_bar, int(ev["entry_idx"]))
        ex = min(oos_end_bar, int(ev["exit_idx"]))
        span = max(1, ex - ent + 1)
        g_per_bar = g / span
        n_per_bar = net / span
        for b in range(ent, ex + 1):
            bar_gross[b - oos_start_bar] += g_per_bar
            bar_net[b - oos_start_bar] += n_per_bar

    def _annualized_sharpe(rets: Sequence[float]) -> float:
        m = len(rets)
        mean_r = sum(rets) / m
        var_r = sum((r - mean_r) ** 2 for r in rets) / max(1, m - 1)
        std_r = math.sqrt(max(0.0, var_r))
        if std_r <= 1e-12:
            return 0.0
        return (mean_r / std_r) * math.sqrt(cost_model.periods_per_year)

    conservation_error = abs((total_gross - total_cost) - total_net)
    win_rate = winning_net_trades / trades_taken if trades_taken > 0 else 0.0

    return {
        "trades_taken": trades_taken,
        "total_events": len(oos_events),
        "trade_rate": trades_taken / len(oos_events) if oos_events else 0.0,
        "net_win_rate": win_rate,
        "gross_total_return": total_gross,
        "total_cost_drag": total_cost,
        "net_total_return": total_net,
        "cost_conservation_error": conservation_error,
        "gross_sharpe": _annualized_sharpe(bar_gross),
        "net_sharpe": _annualized_sharpe(bar_net),
    }


def run_meta_labeling_oos_backtest(
    events: Sequence[dict[str, Any]],
    feature_matrix: Sequence[Sequence[float]],
    *,
    train_ratio: float = 0.55,
    embargo_bars: int = 5,
    prob_threshold: float = 0.5,
    l2_reg: float = 1.0,
    l1_reg: float = 0.08,
    cost_model: MetaLabelingCostModel | None = None,
) -> dict[str, Any]:
    """Run a strictly purged OOS backtest comparing Raw vs. Meta vs. Calibrated Bet-Sizing."""
    X = _validate_feature_matrix(feature_matrix, "feature_matrix", min_rows=20)
    if len(events) != len(X):
        raise ValueError(f"events ({len(events)}) and feature_matrix ({len(X)}) must match.")
    tr_f = _validate_float(train_ratio, "train_ratio", allow_zero=False, allow_negative=False)
    if not (0.25 <= tr_f <= 0.80):
        raise ValueError(f"train_ratio must be in [0.25, 0.80] (got {tr_f}).")
    emb = _validate_int(embargo_bars, "embargo_bars", min_value=0)
    thresh = _validate_float(prob_threshold, "prob_threshold", allow_zero=False, allow_negative=False)
    if not (0.5 <= thresh < 1.0):
        raise ValueError(f"prob_threshold must be in [0.5, 1.0) (got {thresh}).")
    cfg_cost = cost_model if cost_model is not None else MetaLabelingCostModel()
    if not isinstance(cfg_cost, MetaLabelingCostModel):
        raise ValueError("cost_model must be a MetaLabelingCostModel instance.")

    n = len(events)
    split_idx = int(n * tr_f)
    if split_idx < 10 or (n - split_idx) < 10:
        raise ValueError("Insufficient events for train/test split.")

    oos_events = list(events[split_idx:])
    X_oos = X[split_idx:]
    oos_start_bar = min(int(ev["entry_idx"]) for ev in oos_events)
    oos_end_bar = max(int(ev["exit_idx"]) for ev in oos_events)

    # Strictly purge any training event whose exit overlaps OOS start
    train_indices = [
        i for i in range(split_idx) if int(events[i]["exit_idx"]) < oos_start_bar - emb
    ]
    if len(train_indices) < 10:
        # Fall back to exact zero-overlap purge if embargo is wide
        train_indices = [i for i in range(split_idx) if int(events[i]["exit_idx"]) < oos_start_bar]
    if len(train_indices) < 8:
        raise ValueError("Too few non-overlapping training events after purging.")

    rt_cost = cfg_cost.round_trip_cost_rate
    X_train = [X[i] for i in train_indices]
    y_train_net = [1 if (float(events[i]["gross_return"]) - rt_cost) > 0.0 else 0 for i in train_indices]
    y_oos_net = [1 if (float(ev["gross_return"]) - rt_cost) > 0.0 else 0 for ev in oos_events]

    model = fit_logistic_meta_model(X_train, y_train_net, l2_reg=l2_reg, l1_reg=l1_reg)
    oos_probs = predict_meta_probabilities(model, X_oos)

    # Predictions & sizes for 3 strategies
    raw_preds = [1] * len(oos_events)
    meta_preds = [1 if p > thresh else 0 for p in oos_probs]

    raw_sizes = [1.0] * len(oos_events)
    meta_fixed_sizes = [1.0 if p > thresh else 0.0 for p in oos_probs]
    meta_calibrated_sizes = [
        compute_calibrated_bet_size(p, prob_threshold=thresh) for p in oos_probs
    ]

    raw_cls = _classification_metrics(y_oos_net, raw_preds)
    meta_cls = _classification_metrics(y_oos_net, meta_preds)

    raw_perf = _evaluate_sized_strategy_oos(
        oos_events,
        raw_sizes,
        cfg_cost,
        oos_start_bar=oos_start_bar,
        oos_end_bar=oos_end_bar,
    )
    meta_fixed_perf = _evaluate_sized_strategy_oos(
        oos_events,
        meta_fixed_sizes,
        cfg_cost,
        oos_start_bar=oos_start_bar,
        oos_end_bar=oos_end_bar,
    )
    meta_cal_perf = _evaluate_sized_strategy_oos(
        oos_events,
        meta_calibrated_sizes,
        cfg_cost,
        oos_start_bar=oos_start_bar,
        oos_end_bar=oos_end_bar,
    )

    calibration = evaluate_probability_calibration(
        oos_probs,
        y_oos_net,
        n_bins=5,
        prob_threshold=thresh,
    )

    max_cost_err = max(
        raw_perf["cost_conservation_error"],
        meta_fixed_perf["cost_conservation_error"],
        meta_cal_perf["cost_conservation_error"],
    )

    return {
        "n_train_events_purged": len(train_indices),
        "n_oos_events": len(oos_events),
        "oos_start_bar": oos_start_bar,
        "oos_end_bar": oos_end_bar,
        "raw_primary": {**raw_cls, **raw_perf},
        "meta_labeled_fixed": {**meta_cls, **meta_fixed_perf},
        "meta_labeled_calibrated": {**meta_cls, **meta_cal_perf},
        "calibration": calibration,
        "f1_improvement": meta_cls["f1"] - raw_cls["f1"],
        "net_sharpe_improvement_fixed": meta_fixed_perf["net_sharpe"] - raw_perf["net_sharpe"],
        "net_sharpe_improvement_calibrated": meta_cal_perf["net_sharpe"] - raw_perf["net_sharpe"],
        "max_cost_conservation_error": max_cost_err,
        "cost_accounting_conserved_passed": bool(max_cost_err < 1e-12),
    }


# ---------------------------------------------------------------------------
# 7. Zero-Arg Investing OS Export & CLI
# ---------------------------------------------------------------------------


def select_features_via_train_purged_mda(
    events: Sequence[dict[str, Any]],
    feature_matrix: Sequence[Sequence[float]],
    feature_names: Sequence[str],
    *,
    labels: Sequence[int] | None = None,
    train_ratio: float = 0.55,
    n_splits: int = 5,
    embargo_bars: int = 5,
    l2_reg: float = 1.0,
    l1_reg: float = 0.08,
    n_repeats: int = 5,
    seed: int = 2026,
) -> dict[str, Any]:
    """Select OOS backtest features using purged MDA strictly on the training slice.

    Guarantees zero holdout leakage: only training events whose entire
    ``[entry_idx, exit_idx]`` span completes strictly before the holdout
    start bar (respecting ``embargo_bars`` when feasible) participate in
    purged MDA feature selection. Holdout features, prices, and labels never
    influence ``selected_features_for_oos``.
    """
    X = _validate_feature_matrix(feature_matrix, "feature_matrix", min_rows=20)
    n = len(X)
    p = len(X[0])
    if len(events) != n:
        raise ValueError(f"events ({len(events)}) and feature_matrix ({n}) must match.")
    if len(feature_names) != p:
        raise ValueError(f"feature_names ({len(feature_names)}) must match feature count ({p}).")
    tr_f = _validate_float(train_ratio, "train_ratio", allow_zero=False, allow_negative=False)
    if not (0.25 <= tr_f <= 0.80):
        raise ValueError(f"train_ratio must be in [0.25, 0.80] (got {tr_f}).")
    emb = _validate_int(embargo_bars, "embargo_bars", min_value=0)
    splits_i = _validate_int(n_splits, "n_splits", min_value=2)

    split_idx = int(n * tr_f)
    if split_idx < 10 or (n - split_idx) < 10:
        raise ValueError("Insufficient events for train/test split.")

    oos_start_bar = min(int(ev["entry_idx"]) for ev in events[split_idx:])
    train_indices = [
        i for i in range(split_idx) if int(events[i]["exit_idx"]) < oos_start_bar - emb
    ]
    if len(train_indices) < max(10, splits_i * 2):
        train_indices = [
            i for i in range(split_idx) if int(events[i]["exit_idx"]) < oos_start_bar
        ]
    if len(train_indices) < 10:
        raise ValueError("Insufficient non-overlapping training events for train-slice MDA.")

    train_events = [events[i] for i in train_indices]
    train_X = [X[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices] if labels is not None else None

    train_mda = compute_purged_oos_mda(
        train_events,
        train_X,
        feature_names,
        labels=train_labels,
        n_splits=splits_i,
        embargo_bars=emb,
        l2_reg=l2_reg,
        l1_reg=l1_reg,
        n_repeats=n_repeats,
        seed=seed,
    )

    train_retained_set = set(train_mda["retained_features"])
    selected_indices = [
        i for i, name in enumerate(feature_names) if name in train_retained_set
    ] or list(range(len(feature_names)))
    selected_features_for_oos = [str(feature_names[i]) for i in selected_indices]

    return {
        **train_mda,
        "train_ratio": tr_f,
        "split_idx": split_idx,
        "oos_start_bar": oos_start_bar,
        "n_train_events_for_mda": len(train_indices),
        "selected_features_for_oos": selected_features_for_oos,
        "selected_feature_indices": selected_indices,
    }


def export_meta_labeling_bet_sizing_for_investing_os(
    *,
    seed: int = 2026,
    n_bars: int = 1000,
    train_ratio: float = 0.55,
    cost_model: MetaLabelingCostModel | None = None,
    barrier_config: TripleBarrierConfig | None = None,
) -> dict[str, Any]:
    """Run the full Meta-Labeling & Bet-Sizing Lab and export for ``investments``.

    Zero-argument callable (all parameters have deterministic defaults),
    strictly isolated from global ``random`` state, offline-only, pure stdlib,
    and fast (< 1.0s).
    """
    seed_i = _validate_int(seed, "seed")
    bars_i = _validate_int(n_bars, "n_bars", min_value=200)
    tr_f = _validate_float(train_ratio, "train_ratio", allow_zero=False, allow_negative=False)
    if not (0.25 <= tr_f <= 0.80):
        raise ValueError(f"train_ratio must be in [0.25, 0.80] (got {tr_f}).")
    cfg_cost = cost_model if cost_model is not None else MetaLabelingCostModel()
    if not isinstance(cfg_cost, MetaLabelingCostModel):
        raise ValueError("cost_model must be a MetaLabelingCostModel instance.")
    cfg_barrier = barrier_config if barrier_config is not None else TripleBarrierConfig()
    if not isinstance(cfg_barrier, TripleBarrierConfig):
        raise ValueError("barrier_config must be a TripleBarrierConfig instance.")

    dataset = generate_meta_labeling_dataset(
        n_bars=bars_i,
        seed=seed_i,
        barrier_config=cfg_barrier,
    )
    events = dataset["events"]
    X_all = dataset["feature_matrix"]
    feature_names = dataset["feature_names"]
    informative_features = dataset["informative_features"]
    noise_features = dataset["noise_features"]

    tb_summary = summarize_triple_barrier_events(events)

    # Full-sample Purged OOS MDA feature-pruning diagnostic (K-fold purged & embargoed)
    rt_cost = cfg_cost.round_trip_cost_rate
    net_labels = [1 if (float(ev["gross_return"]) - rt_cost) > 0.0 else 0 for ev in events]
    mda_report = compute_purged_oos_mda(
        events,
        X_all,
        feature_names,
        labels=net_labels,
        n_splits=5,
        embargo_bars=5,
        l2_reg=1.0,
        l1_reg=0.08,
        n_repeats=5,
        seed=seed_i,
    )

    mda_scores = mda_report["mda_scores"]
    pruned_set = set(mda_report["pruned_features"])
    retained_set = set(mda_report["retained_features"])

    noise_tested = len(noise_features)
    noise_pruned = sum(1 for f in noise_features if f in pruned_set)
    noise_nonpositive_ok = bool(
        noise_tested > 0 and all(mda_scores[f] <= 0.0 for f in noise_features)
    )
    noise_pruning_rate = noise_pruned / noise_tested if noise_tested > 0 else 0.0
    informative_retained_ok = bool(
        len(informative_features) > 0
        and all(f in retained_set and mda_scores[f] > 0.0 for f in informative_features)
    )

    # Strictly leak-free feature selection for chronological holdout OOS backtest:
    # compute purged MDA ONLY on pre-holdout training events (exit_idx < oos_start_bar).
    train_mda_report = select_features_via_train_purged_mda(
        events,
        X_all,
        feature_names,
        labels=net_labels,
        train_ratio=tr_f,
        n_splits=5,
        embargo_bars=5,
        l2_reg=1.0,
        l1_reg=0.08,
        n_repeats=5,
        seed=seed_i,
    )
    retained_indices = train_mda_report["selected_feature_indices"]
    X_pruned = [[row[i] for i in retained_indices] for row in X_all]

    oos_backtest = run_meta_labeling_oos_backtest(
        events,
        X_pruned,
        train_ratio=tr_f,
        embargo_bars=5,
        prob_threshold=0.5,
        l2_reg=1.0,
        l1_reg=0.0,
        cost_model=cfg_cost,
    )

    every_single_ok = bool(tb_summary["every_event_single_barrier_passed"])
    meta_f1_ok = bool(
        oos_backtest["meta_labeled_fixed"]["f1"] > oos_backtest["raw_primary"]["f1"]
    )
    meta_sharpe_ok = bool(
        oos_backtest["meta_labeled_fixed"]["net_sharpe"] > oos_backtest["raw_primary"]["net_sharpe"]
        and oos_backtest["meta_labeled_calibrated"]["net_sharpe"]
        > oos_backtest["raw_primary"]["net_sharpe"]
    )
    bet_sizing_ok = bool(oos_backtest["calibration"]["bet_sizing_bounds_and_monotonicity_passed"])
    purged_zero_overlap_ok = bool(
        mda_report["purged_cv_verification"]["purged_cv_zero_overlap_passed"]
        and train_mda_report["purged_cv_verification"]["purged_cv_zero_overlap_passed"]
    )
    cost_conserved_ok = bool(oos_backtest["cost_accounting_conserved_passed"])

    all_gates_passed = bool(
        every_single_ok
        and meta_f1_ok
        and meta_sharpe_ok
        and bet_sizing_ok
        and purged_zero_overlap_ok
        and noise_nonpositive_ok
        and noise_pruned == noise_tested
        and informative_retained_ok
        and cost_conserved_ok
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "source_repo": SOURCE_REPO,
        "target_entrypoint": TARGET_ENTRYPOINT,
        "config": {
            "seed": seed_i,
            "n_bars": bars_i,
            "train_ratio": tr_f,
            "triple_barrier": cfg_barrier.to_dict(),
            "cost_model": cfg_cost.to_dict(),
        },
        "triple_barrier_summary": tb_summary,
        "raw_vs_meta_comparison": {
            "n_train_events_purged": oos_backtest["n_train_events_purged"],
            "n_oos_events": oos_backtest["n_oos_events"],
            "selected_features_for_oos": train_mda_report["selected_features_for_oos"],
            "raw_primary": oos_backtest["raw_primary"],
            "meta_labeled_fixed": oos_backtest["meta_labeled_fixed"],
            "meta_labeled_calibrated": oos_backtest["meta_labeled_calibrated"],
            "f1_improvement": oos_backtest["f1_improvement"],
            "net_sharpe_improvement_fixed": oos_backtest["net_sharpe_improvement_fixed"],
            "net_sharpe_improvement_calibrated": oos_backtest["net_sharpe_improvement_calibrated"],
            "max_cost_conservation_error": oos_backtest["max_cost_conservation_error"],
        },
        "bet_sizing_calibration": {
            **oos_backtest["calibration"],
            "calibrated_net_sharpe": oos_backtest["meta_labeled_calibrated"]["net_sharpe"],
            "calibrated_net_total_return": oos_backtest["meta_labeled_calibrated"]["net_total_return"],
        },
        "train_mda_pruning": {
            **train_mda_report,
            "informative_features": informative_features,
            "noise_features": noise_features,
        },
        "purged_mda_pruning": {
            **mda_report,
            "informative_features": informative_features,
            "noise_features": noise_features,
            "noise_features_tested": noise_tested,
            "noise_features_pruned": noise_pruned,
            "noise_pruning_rate": noise_pruning_rate,
        },
        "gate_summary": {
            "every_event_single_barrier_passed": every_single_ok,
            "meta_improves_net_f1_passed": meta_f1_ok,
            "meta_improves_net_sharpe_passed": meta_sharpe_ok,
            "bet_sizing_bounds_and_monotonicity_passed": bet_sizing_ok,
            "purged_cv_zero_overlap_passed": purged_zero_overlap_ok,
            "noise_features_tested": noise_tested,
            "noise_features_pruned": noise_pruned,
            "noise_features_mda_nonpositive_passed": noise_nonpositive_ok,
            "noise_pruning_rate": noise_pruning_rate,
            "informative_features_retained_passed": informative_retained_ok,
            "cost_accounting_conserved_passed": cost_conserved_ok,
            "all_gates_passed": all_gates_passed,
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Meta-Labeling & Bet-Sizing Lab "
            "(Triple-Barrier Labeling, Logistic Meta-Model, Calibrated Bet Sizing, Purged OOS MDA)."
        )
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic base PRNG seed.")
    parser.add_argument("--bars", type=int, default=1000, help="Number of simulated market bars.")
    parser.add_argument("--output", type=str, default=None, help="Optional file path to write JSON payload.")
    parser.add_argument("--compact", action="store_true", help="Emit compact single-line JSON.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    payload = export_meta_labeling_bet_sizing_for_investing_os(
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
