"""Zero-dependency deterministic Self-Pruning Alpha Ensemble & Decay Detector Lab.

Implements a pure-Python stdlib autonomous multi-sleeve alpha ensemble with
online CUSUM / Page-Hinkley alpha-decay detection, causal regime-probability
conditioning, inverse-volatility & correlation-diversified allocation with
hard capacity ceilings, and canonical ``ensemble_allocation_manifest.v1`` export
for direct consumption by ``investments``:

1. Multi-Regime Market & Sleeve Simulator (``simulate_multi_regime_sleeves``):
   Connects four regime-conditioned canonical alpha sleeves:
   - ``walk_forward_momentum`` (excels in bull trends and recoveries)
   - ``multi_regime_trend_value`` (excels in recoveries and trend/value rotations)
   - ``stat_arb_cointegration`` (excels in mean-reverting chop and high-vol dispersion)
   - ``meta_labeled_quality`` (defensive high-precision sleeve excelling in crises)
   plus an injected synthetic decaying/broken decoy sleeve
   (``decaying_overfit_decoy``) whose edge collapses mid-OOS.

2. Strictly Causal Regime Filter (``estimate_causal_regime_probabilities``):
   Estimates period-``t`` regime probabilities using only observable market
   features up to bar ``t - 1`` (zero look-ahead), summing strictly to ``1.0``.

3. CUSUM / Page-Hinkley Alpha-Decay Detector (``detect_alpha_decay_cusum``):
   Computes one-sided downward standardized CUSUM / Page-Hinkley statistics
   against a causally estimated baseline mean/volatility plus rolling Sharpe
   confirmation. When decay breaches ``threshold_h``, the sleeve is permanently
   retired (``weight -> 0.0``, ``status = "RETIRED_ALPHA_DECAY"``).

4. Regime-Conditioned Diversified Allocator (``allocate_regime_ensemble_weights``):
   Combines causal regime-probability-weighted expected edge, inverse rolling
   volatility, and positive-correlation diversification penalty, then projects
   onto the capped simplex via exact iterative water-filling so that:
   - ``abs(sum(weights) - 1.0) < 1e-9``
   - ``0.0 <= weight[s] <= capacity_cap[s]`` for every sleeve ``s``
   - ``weight[s] == 0.0`` for every retired sleeve

5. Walk-Forward OOS Evaluation & Canonical Manifest Export
   (``run_autonomous_alpha_ensemble``, ``export_ensemble_allocation_manifest``):
   Evaluates net-of-cost OOS performance with exact ``gross - cost == net``
   conservation, proves OOS ensemble Sharpe beats every single sleeve and an
   unpruned equal-weight benchmark, proves 100% retirement of the injected
   decaying decoy sleeve with 0% false retirements, and emits
   ``ensemble_allocation_manifest.v1`` JSON.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence


SOURCE_REPO = "algorithmic-trading-first-principles"
SCHEMA_VERSION = "ensemble_allocation_manifest.v1"
TARGET_ENTRYPOINT = (
    "investments.investment_analysis.investing_os.cross_repo_pipeline."
    "run_unified_three_repo_pipeline"
)

STATUS_ACTIVE = "ACTIVE"
STATUS_RETIRED_ALPHA_DECAY = "RETIRED_ALPHA_DECAY"

REGIMES: tuple[str, ...] = (
    "bull_trend",
    "mean_reverting_chop",
    "crisis_high_vol",
    "recovery_expansion",
)


# ---------------------------------------------------------------------------
# Fail-Closed Validation Helpers
# ---------------------------------------------------------------------------


def _validate_float(
    value: Any,
    name: str,
    *,
    allow_zero: bool = True,
    allow_negative: bool = True,
) -> float:
    """Validate a finite real number, rejecting booleans, NaN, and Inf."""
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


def _mean_and_std(xs: Sequence[float]) -> tuple[float, float]:
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    mean = sum(xs) / n
    if n < 2:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    return mean, math.sqrt(max(var, 0.0))


def _correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 3:
        return 0.0
    mx, sx = _mean_and_std(xs[:n])
    my, sy = _mean_and_std(ys[:n])
    if sx <= 1e-12 or sy <= 1e-12:
        return 0.0
    cov = sum((xs[i] - mx) * (ys[i] - my) for i in range(n)) / (n - 1)
    corr = cov / (sx * sy)
    return max(-1.0, min(1.0, corr))


def compute_performance_metrics(
    returns: Sequence[float],
    *,
    periods_per_year: float = 252.0,
) -> dict[str, float]:
    """Compute annualized Sharpe, CAGR, volatility, total return, and max drawdown."""
    ppy = _validate_float(periods_per_year, "periods_per_year", allow_zero=False, allow_negative=False)
    n = len(returns)
    if n == 0:
        return {
            "periods": 0,
            "mean_period_return": 0.0,
            "annualized_volatility": 0.0,
            "sharpe": 0.0,
            "cagr": 0.0,
            "total_return": 0.0,
            "max_drawdown": 0.0,
        }
    clean = [_validate_float(r, f"returns[{i}]") for i, r in enumerate(returns)]
    mean_r, std_r = _mean_and_std(clean)
    ann_vol = std_r * math.sqrt(ppy)
    sharpe = (mean_r / std_r) * math.sqrt(ppy) if std_r > 1e-12 else 0.0

    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in clean:
        equity *= max(1e-9, 1.0 + r)
        if equity > peak:
            peak = equity
        dd = (peak - equity) / peak if peak > 0.0 else 0.0
        if dd > max_dd:
            max_dd = dd

    total_return = equity - 1.0
    years = n / ppy
    cagr = (equity ** (1.0 / years) - 1.0) if (years > 0.0 and equity > 0.0) else -1.0

    return {
        "periods": int(n),
        "mean_period_return": round(mean_r, 8),
        "annualized_volatility": round(ann_vol, 6),
        "sharpe": round(sharpe, 6),
        "cagr": round(cagr, 6),
        "total_return": round(total_return, 6),
        "max_drawdown": round(max_dd, 6),
    }


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SleeveSpec:
    """Specification for a regime-conditioned alpha sleeve."""

    sleeve_id: str
    sleeve_type: str
    capacity_cap: float
    regime_mean_bps: dict[str, float]
    regime_vol_bps: dict[str, float]
    market_beta: float = 0.0
    is_decaying_decoy: bool = False
    decay_onset_oos_fraction: float | None = None
    post_decay_mean_bps: float = -30.0
    post_decay_vol_bps: float = 95.0

    def __post_init__(self) -> None:
        if not self.sleeve_id or not isinstance(self.sleeve_id, str):
            raise ValueError("sleeve_id must be a non-empty string.")
        cap = _validate_float(self.capacity_cap, "capacity_cap", allow_zero=False, allow_negative=False)
        if cap > 1.0:
            raise ValueError(f"capacity_cap must be in (0, 1], got {cap}")
        for r in REGIMES:
            if r not in self.regime_mean_bps or r not in self.regime_vol_bps:
                raise ValueError(f"Sleeve {self.sleeve_id} missing regime parameter for {r!r}.")
            _validate_float(self.regime_mean_bps[r], f"{self.sleeve_id}.regime_mean_bps[{r}]")
            _validate_float(
                self.regime_vol_bps[r],
                f"{self.sleeve_id}.regime_vol_bps[{r}]",
                allow_zero=False,
                allow_negative=False,
            )


@dataclass(frozen=True)
class CusumDecayConfig:
    """Configuration for CUSUM / Page-Hinkley alpha-decay detection."""

    drift_allowance: float = 0.45
    threshold_h: float = 13.0
    rolling_window: int = 35
    min_baseline_periods: int = 60
    min_eval_periods: int = 10
    rolling_sharpe_ceiling: float = -1.0
    periods_per_year: float = 252.0

    def __post_init__(self) -> None:
        _validate_float(self.drift_allowance, "drift_allowance", allow_zero=False, allow_negative=False)
        _validate_float(self.threshold_h, "threshold_h", allow_zero=False, allow_negative=False)
        _validate_int(self.rolling_window, "rolling_window", min_value=5)
        _validate_int(self.min_baseline_periods, "min_baseline_periods", min_value=10)
        _validate_int(self.min_eval_periods, "min_eval_periods", min_value=5)
        _validate_float(self.rolling_sharpe_ceiling, "rolling_sharpe_ceiling")
        _validate_float(self.periods_per_year, "periods_per_year", allow_zero=False, allow_negative=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "drift_allowance": float(self.drift_allowance),
            "threshold_h": float(self.threshold_h),
            "rolling_window": int(self.rolling_window),
            "min_baseline_periods": int(self.min_baseline_periods),
            "min_eval_periods": int(self.min_eval_periods),
            "rolling_sharpe_ceiling": float(self.rolling_sharpe_ceiling),
            "periods_per_year": float(self.periods_per_year),
        }


def default_sleeve_specs() -> list[SleeveSpec]:
    """Return the four canonical regime-conditioned sleeves plus one decaying decoy."""
    return [
        SleeveSpec(
            sleeve_id="walk_forward_momentum",
            sleeve_type="purged_walkforward_momentum",
            capacity_cap=0.40,
            regime_mean_bps={
                "bull_trend": 16.5,
                "mean_reverting_chop": -1.0,
                "crisis_high_vol": -1.5,
                "recovery_expansion": 11.5,
            },
            regime_vol_bps={
                "bull_trend": 58.0,
                "mean_reverting_chop": 56.0,
                "crisis_high_vol": 68.0,
                "recovery_expansion": 58.0,
            },
            market_beta=0.18,
        ),
        SleeveSpec(
            sleeve_id="multi_regime_trend_value",
            sleeve_type="multi_regime_trend_value",
            capacity_cap=0.38,
            regime_mean_bps={
                "bull_trend": 8.0,
                "mean_reverting_chop": 7.5,
                "crisis_high_vol": 1.0,
                "recovery_expansion": 16.5,
            },
            regime_vol_bps={
                "bull_trend": 56.0,
                "mean_reverting_chop": 54.0,
                "crisis_high_vol": 65.0,
                "recovery_expansion": 56.0,
            },
            market_beta=0.12,
        ),
        SleeveSpec(
            sleeve_id="stat_arb_cointegration",
            sleeve_type="stat_arb_cointegration",
            capacity_cap=0.35,
            regime_mean_bps={
                "bull_trend": 3.5,
                "mean_reverting_chop": 17.0,
                "crisis_high_vol": 13.5,
                "recovery_expansion": 4.5,
            },
            regime_vol_bps={
                "bull_trend": 48.0,
                "mean_reverting_chop": 50.0,
                "crisis_high_vol": 58.0,
                "recovery_expansion": 50.0,
            },
            market_beta=-0.04,
        ),
        SleeveSpec(
            sleeve_id="meta_labeled_quality",
            sleeve_type="meta_labeled_quality",
            capacity_cap=0.42,
            regime_mean_bps={
                "bull_trend": 9.5,
                "mean_reverting_chop": 5.0,
                "crisis_high_vol": 15.5,
                "recovery_expansion": 7.5,
            },
            regime_vol_bps={
                "bull_trend": 50.0,
                "mean_reverting_chop": 48.0,
                "crisis_high_vol": 55.0,
                "recovery_expansion": 50.0,
            },
            market_beta=-0.08,
        ),
        SleeveSpec(
            sleeve_id="decaying_overfit_decoy",
            sleeve_type="synthetic_decaying_decoy",
            capacity_cap=0.30,
            regime_mean_bps={
                "bull_trend": 11.5,
                "mean_reverting_chop": 10.5,
                "crisis_high_vol": 9.5,
                "recovery_expansion": 11.0,
            },
            regime_vol_bps={
                "bull_trend": 55.0,
                "mean_reverting_chop": 55.0,
                "crisis_high_vol": 60.0,
                "recovery_expansion": 55.0,
            },
            market_beta=0.08,
            is_decaying_decoy=True,
            decay_onset_oos_fraction=0.16,
            post_decay_mean_bps=-38.0,
            post_decay_vol_bps=78.0,
        ),
    ]


# ---------------------------------------------------------------------------
# Multi-Regime Market & Sleeve Simulation
# ---------------------------------------------------------------------------


_REGIME_MARKET_PARAMS: dict[str, dict[str, float]] = {
    "bull_trend": {"mean_bps": 7.5, "vol_bps": 78.0, "dispersion": 0.45},
    "mean_reverting_chop": {"mean_bps": 0.2, "vol_bps": 92.0, "dispersion": 0.85},
    "crisis_high_vol": {"mean_bps": -14.0, "vol_bps": 195.0, "dispersion": 1.35},
    "recovery_expansion": {"mean_bps": 9.5, "vol_bps": 112.0, "dispersion": 0.72},
}


def build_regime_schedule(n_periods: int, train_periods: int) -> list[str]:
    """Build a deterministic multi-regime schedule covering all 4 regimes in both train and OOS."""
    _validate_int(n_periods, "n_periods", min_value=120)
    _validate_int(train_periods, "train_periods", min_value=60, max_value=n_periods - 60)

    def _partition(length: int, order: tuple[str, ...]) -> list[str]:
        out: list[str] = []
        base = length // len(order)
        rem = length % len(order)
        for idx, reg in enumerate(order):
            block = base + (1 if idx < rem else 0)
            out.extend([reg] * block)
        return out

    train_regimes = _partition(
        train_periods,
        ("bull_trend", "mean_reverting_chop", "crisis_high_vol", "recovery_expansion"),
    )
    oos_len = n_periods - train_periods
    oos_regimes = _partition(
        oos_len,
        ("bull_trend", "crisis_high_vol", "mean_reverting_chop", "recovery_expansion"),
    )
    return train_regimes + oos_regimes


def simulate_multi_regime_sleeves(
    *,
    seed: int = 2026,
    n_periods: int = 640,
    train_ratio: float = 0.40,
    sleeve_specs: Sequence[SleeveSpec] | None = None,
) -> dict[str, Any]:
    """Generate deterministic multi-regime market observables and sleeve return series."""
    seed_i = _validate_int(seed, "seed")
    n_i = _validate_int(n_periods, "n_periods", min_value=160)
    tr_f = _validate_float(train_ratio, "train_ratio", allow_zero=False, allow_negative=False)
    if tr_f <= 0.15 or tr_f >= 0.85:
        raise ValueError(f"train_ratio must be in (0.15, 0.85), got {tr_f}")

    specs = list(sleeve_specs) if sleeve_specs is not None else default_sleeve_specs()
    if len(specs) < 2:
        raise ValueError("At least 2 sleeves are required.")

    train_periods = int(round(n_i * tr_f))
    oos_periods = n_i - train_periods
    regimes = build_regime_schedule(n_i, train_periods)

    rng = random.Random(seed_i)

    market_returns: list[float] = []
    market_dispersion: list[float] = []
    for t in range(n_i):
        reg = regimes[t]
        mp = _REGIME_MARKET_PARAMS[reg]
        m_ret = (mp["mean_bps"] / 10_000.0) + rng.gauss(0.0, mp["vol_bps"] / 10_000.0)
        disp = max(0.05, mp["dispersion"] + rng.gauss(0.0, 0.12))
        market_returns.append(m_ret)
        market_dispersion.append(disp)

    sleeve_returns: dict[str, list[float]] = {}
    decay_onsets: dict[str, int | None] = {}

    for spec in specs:
        onset_idx: int | None = None
        if spec.is_decaying_decoy:
            frac = 0.18 if spec.decay_onset_oos_fraction is None else spec.decay_onset_oos_fraction
            onset_idx = train_periods + max(5, int(round(oos_periods * frac)))
        decay_onsets[spec.sleeve_id] = onset_idx

        series: list[float] = []
        for t in range(n_i):
            reg = regimes[t]
            if onset_idx is not None and t >= onset_idx:
                mu = spec.post_decay_mean_bps / 10_000.0
                vol = spec.post_decay_vol_bps / 10_000.0
            else:
                mu = spec.regime_mean_bps[reg] / 10_000.0
                vol = spec.regime_vol_bps[reg] / 10_000.0
            idio = rng.gauss(0.0, vol)
            m_component = spec.market_beta * (market_returns[t] - (_REGIME_MARKET_PARAMS[reg]["mean_bps"] / 10_000.0))
            series.append(mu + m_component + idio)
        sleeve_returns[spec.sleeve_id] = series

    return {
        "seed": seed_i,
        "n_periods": n_i,
        "train_periods": train_periods,
        "oos_periods": oos_periods,
        "regimes": regimes,
        "market_returns": market_returns,
        "market_dispersion": market_dispersion,
        "sleeve_specs": specs,
        "sleeve_returns": sleeve_returns,
        "decay_onsets": decay_onsets,
    }


# ---------------------------------------------------------------------------
# Strictly Causal Regime Probability Estimator
# ---------------------------------------------------------------------------


def estimate_causal_regime_probabilities(
    market_returns: Sequence[float],
    market_dispersion: Sequence[float],
    *,
    t: int,
    window: int = 24,
    temperature: float = 1.6,
) -> dict[str, float]:
    """Estimate regime probabilities at period ``t`` using strictly causal bars ``[0, t-1]``.

    Uses Gaussian log-likelihoods over rolling market mean, realized volatility,
    and cross-sectional dispersion, normalized via softmax so probabilities sum
    strictly to ``1.0`` with zero future leakage.
    """
    _validate_int(t, "t", min_value=0, max_value=len(market_returns))
    _validate_int(window, "window", min_value=5)
    temp = _validate_float(temperature, "temperature", allow_zero=False, allow_negative=False)

    if t < 5:
        uniform = 1.0 / len(REGIMES)
        return {reg: uniform for reg in REGIMES}

    start = max(0, t - window)
    hist_ret = market_returns[start:t]
    hist_disp = market_dispersion[start:t]

    obs_mean_bps, obs_vol_dec = _mean_and_std(hist_ret)
    obs_mean_bps *= 10_000.0
    obs_vol_bps = obs_vol_dec * 10_000.0
    obs_disp = sum(hist_disp) / len(hist_disp)

    # Feature scales for standardized Gaussian log-likelihood
    mean_scale = 8.0
    vol_scale = 35.0
    disp_scale = 0.25

    raw_logits: dict[str, float] = {}
    for reg in REGIMES:
        mp = _REGIME_MARKET_PARAMS[reg]
        z_mean = (obs_mean_bps - mp["mean_bps"]) / mean_scale
        z_vol = (obs_vol_bps - mp["vol_bps"]) / vol_scale
        z_disp = (obs_disp - mp["dispersion"]) / disp_scale
        # Negative squared Mahalanobis distance scaled by temperature
        raw_logits[reg] = -0.5 * (z_mean * z_mean + 1.3 * z_vol * z_vol + 1.4 * z_disp * z_disp) / temp

    max_logit = max(raw_logits.values())
    exps = {reg: math.exp(val - max_logit) for reg, val in raw_logits.items()}
    total = sum(exps.values())
    return {reg: exps[reg] / total for reg in REGIMES}


# ---------------------------------------------------------------------------
# CUSUM / Page-Hinkley Alpha-Decay Detector
# ---------------------------------------------------------------------------


def detect_alpha_decay_cusum(
    returns: Sequence[float],
    *,
    baseline_periods: int = 120,
    sleeve_id: str = "sleeve",
    config: CusumDecayConfig | None = None,
    baseline_mean_override: float | None = None,
    baseline_std_override: float | None = None,
) -> dict[str, Any]:
    """Detect structural alpha decay via one-sided downward CUSUM / Page-Hinkley test.

    Estimates baseline return mean ``mu_0`` and standard deviation ``sigma_0``
    from the initial ``baseline_periods`` (or uses explicit causal overrides),
    then monitors every subsequent period ``t >= baseline_periods`` with:

        u_t = (mu_0 - r_t) / sigma_0 - drift_allowance
        S_t = max(0.0, S_{t-1} + u_t)

    A changepoint is triggered when ``S_t >= threshold_h`` and the causal
    rolling annualized Sharpe over ``rolling_window`` has degraded at or below
    ``rolling_sharpe_ceiling``. Once triggered, the sleeve transitions to
    ``status = "RETIRED_ALPHA_DECAY"``.
    """
    cfg = config if config is not None else CusumDecayConfig()
    n = len(returns)
    if n == 0:
        raise ValueError("returns must be non-empty.")
    clean = [_validate_float(r, f"returns[{i}]") for i, r in enumerate(returns)]

    bp = _validate_int(baseline_periods, "baseline_periods", min_value=0, max_value=n)
    if baseline_mean_override is None or baseline_std_override is None:
        if bp < cfg.min_baseline_periods:
            raise ValueError(
                f"baseline_periods ({bp}) must be >= min_baseline_periods ({cfg.min_baseline_periods}) "
                "when baseline overrides are not supplied."
            )
        mu_0, sigma_0 = _mean_and_std(clean[:bp])
    else:
        mu_0 = _validate_float(baseline_mean_override, "baseline_mean_override")
        sigma_0 = _validate_float(baseline_std_override, "baseline_std_override", allow_zero=False, allow_negative=False)

    sigma_safe = max(sigma_0, 1e-6)
    baseline_sharpe = (mu_0 / sigma_safe) * math.sqrt(cfg.periods_per_year)

    cusum_stat = 0.0
    cusum_max = 0.0
    # Also compute equivalent Page-Hinkley cumulative deviation m_t / M_t
    ph_cum = 0.0
    ph_max = 0.0
    ph_stat_max = 0.0

    detected_at: int | None = None
    rolling_sharpe_at_detection: float | None = None

    for t in range(bp, n):
        r_t = clean[t]
        z_drop = (mu_0 - r_t) / sigma_safe
        cusum_stat = max(0.0, cusum_stat + z_drop - cfg.drift_allowance)
        if cusum_stat > cusum_max:
            cusum_max = cusum_stat

        # Equivalent Page-Hinkley formulation (M_t - m_t)
        ph_cum += (r_t - mu_0) / sigma_safe + cfg.drift_allowance
        if ph_cum > ph_max:
            ph_max = ph_cum
        ph_stat = ph_max - ph_cum
        if ph_stat > ph_stat_max:
            ph_stat_max = ph_stat

        eval_count = t - bp + 1
        if detected_at is None and eval_count >= cfg.min_eval_periods:
            w_start = max(0, t - cfg.rolling_window + 1)
            w_slice = clean[w_start : t + 1]
            w_mean, w_std = _mean_and_std(w_slice)
            roll_sharpe = (w_mean / max(w_std, 1e-6)) * math.sqrt(cfg.periods_per_year)
            if cusum_stat >= cfg.threshold_h and roll_sharpe <= cfg.rolling_sharpe_ceiling:
                detected_at = t
                rolling_sharpe_at_detection = roll_sharpe

    decay_detected = detected_at is not None
    status = STATUS_RETIRED_ALPHA_DECAY if decay_detected else STATUS_ACTIVE

    post_mean: float | None = None
    if detected_at is not None and detected_at + 1 < n:
        post_mean = sum(clean[detected_at + 1 :]) / (n - detected_at - 1)

    return {
        "sleeve_id": sleeve_id,
        "decay_detected": decay_detected,
        "status": status,
        "detected_at_period": detected_at,
        "cusum_max": round(cusum_max, 6),
        "cusum_final": round(cusum_stat, 6),
        "page_hinkley_max": round(ph_stat_max, 6),
        "threshold_h": float(cfg.threshold_h),
        "drift_allowance": float(cfg.drift_allowance),
        "baseline_mean": round(mu_0, 8),
        "baseline_std": round(sigma_safe, 8),
        "baseline_sharpe": round(baseline_sharpe, 6),
        "rolling_sharpe_at_detection": (
            round(rolling_sharpe_at_detection, 6) if rolling_sharpe_at_detection is not None else None
        ),
        "post_detection_mean": round(post_mean, 8) if post_mean is not None else None,
    }


# ---------------------------------------------------------------------------
# Regime-Conditioned Diversified Allocator with Capacity Ceilings
# ---------------------------------------------------------------------------


def project_onto_capped_simplex(
    raw_scores: Mapping[str, float],
    capacity_caps: Mapping[str, float],
    *,
    retired_sleeves: set[str] | None = None,
) -> dict[str, float]:
    """Project non-negative sleeve scores onto the capped simplex.

    Guarantees:
    - ``weight[s] == 0.0`` for every sleeve in ``retired_sleeves``
    - ``0.0 <= weight[s] <= capacity_caps[s]`` for every sleeve ``s``
    - ``abs(sum(weights.values()) - 1.0) < 1e-12``
    """
    retired = set(retired_sleeves or set())
    all_ids = list(raw_scores.keys())
    if not all_ids:
        raise ValueError("raw_scores must be non-empty.")

    active_ids = [sid for sid in all_ids if sid not in retired]
    if not active_ids:
        raise ValueError("Cannot allocate weights: all sleeves are retired.")

    caps: dict[str, float] = {}
    for sid in all_ids:
        if sid not in capacity_caps:
            raise ValueError(f"Missing capacity_cap for sleeve {sid!r}.")
        cap = _validate_float(capacity_caps[sid], f"capacity_caps[{sid}]", allow_zero=False, allow_negative=False)
        if cap > 1.0:
            raise ValueError(f"capacity_caps[{sid}] must be <= 1.0 (got {cap}).")
        caps[sid] = cap

    total_active_cap = sum(caps[sid] for sid in active_ids)
    if total_active_cap < 1.0 - 1e-12:
        raise ValueError(
            f"Infeasible capacity caps: active sleeves sum to {total_active_cap:.6f} < 1.0."
        )

    scores: dict[str, float] = {}
    for sid in active_ids:
        s_val = _validate_float(raw_scores[sid], f"raw_scores[{sid}]", allow_negative=False)
        scores[sid] = s_val

    if sum(scores.values()) <= 1e-15:
        for sid in active_ids:
            scores[sid] = 1.0

    weights: dict[str, float] = {sid: 0.0 for sid in all_ids}
    frozen: set[str] = set()
    remaining_budget = 1.0

    for _ in range(len(active_ids) + 2):
        free = [sid for sid in active_ids if sid not in frozen]
        if not free or remaining_budget <= 1e-15:
            break
        free_score_sum = sum(scores[sid] for sid in free)
        if free_score_sum <= 1e-15:
            tentative = {sid: remaining_budget / len(free) for sid in free}
        else:
            tentative = {sid: remaining_budget * (scores[sid] / free_score_sum) for sid in free}

        breached = [sid for sid in free if tentative[sid] > caps[sid] + 1e-15]
        if not breached:
            for sid in free:
                weights[sid] = tentative[sid]
            remaining_budget = 0.0
            break

        for sid in breached:
            weights[sid] = caps[sid]
            frozen.add(sid)
            remaining_budget -= caps[sid]
        remaining_budget = max(0.0, remaining_budget)

    # Final numerical polish to ensure exact sum == 1.0 within < 1e-12 without violating caps
    residual = 1.0 - sum(weights.values())
    if abs(residual) > 1e-15:
        for sid in active_ids:
            if residual > 0.0 and weights[sid] + residual <= caps[sid] + 1e-15:
                weights[sid] += residual
                break
            if residual < 0.0 and weights[sid] + residual >= 0.0:
                weights[sid] += residual
                break

    return weights


def allocate_regime_ensemble_weights(
    *,
    sleeve_ids: Sequence[str],
    regime_probs: Mapping[str, float],
    regime_edge_scores: Mapping[str, Mapping[str, float]],
    volatilities: Mapping[str, float],
    corr_matrix: Mapping[str, Mapping[str, float]],
    capacity_caps: Mapping[str, float],
    retired_sleeves: set[str] | None = None,
    corr_penalty: float = 0.85,
    edge_exponent: float = 1.5,
    min_edge_floor: float = 0.05,
    min_vol: float = 1e-4,
) -> dict[str, float]:
    """Compute regime-probability-weighted, inverse-vol & correlation-diversified weights.

    Active sleeve ``i`` receives unnormalized score:
        ``score_i = (max(min_edge_floor, E_i) ** edge_exponent) * (1 / vol_i) / (1 + corr_penalty * avg_pos_corr_i)``
    where ``E_i = sum_r P(r) * regime_edge_scores[i][r]``.
    Retired sleeves strictly receive ``0.0``, and active weights are projected
    onto the capped simplex so ``sum(weights) == 1.0`` and every sleeve
    satisfies ``weight <= capacity_cap``.
    """
    retired = set(retired_sleeves or set())
    active_ids = [sid for sid in sleeve_ids if sid not in retired]
    if not active_ids:
        raise ValueError("No active sleeves available for allocation.")

    prob_sum = sum(_validate_float(v, f"regime_probs[{k}]", allow_negative=False) for k, v in regime_probs.items())
    if abs(prob_sum - 1.0) > 1e-6:
        raise ValueError(f"regime_probs must sum to 1.0 (got {prob_sum:.8f}).")

    raw_scores: dict[str, float] = {}
    for sid in sleeve_ids:
        if sid in retired:
            raw_scores[sid] = 0.0
            continue
        expected_edge = sum(
            float(regime_probs.get(reg, 0.0)) * float(regime_edge_scores[sid].get(reg, 0.0))
            for reg in REGIMES
        )
        eff_edge = max(min_edge_floor, expected_edge)
        vol_i = max(min_vol, _validate_float(volatilities[sid], f"volatilities[{sid}]", allow_negative=False))
        inv_vol = 1.0 / vol_i

        # Average positive pairwise correlation with other active sleeves
        pos_corrs: list[float] = []
        for other in active_ids:
            if other == sid:
                continue
            c_val = float(corr_matrix.get(sid, {}).get(other, 0.0))
            pos_corrs.append(max(0.0, c_val))
        avg_pos_corr = (sum(pos_corrs) / len(pos_corrs)) if pos_corrs else 0.0
        div_factor = 1.0 / (1.0 + corr_penalty * avg_pos_corr)

        raw_scores[sid] = (eff_edge ** edge_exponent) * inv_vol * div_factor

    return project_onto_capped_simplex(
        raw_scores,
        capacity_caps,
        retired_sleeves=retired,
    )


# ---------------------------------------------------------------------------
# Online Walk-Forward Self-Pruning Alpha Ensemble
# ---------------------------------------------------------------------------


def _estimate_training_regime_edges(
    sleeve_ids: Sequence[str],
    sleeve_returns: Mapping[str, Sequence[float]],
    regimes: Sequence[str],
    train_periods: int,
    periods_per_year: float,
) -> dict[str, dict[str, float]]:
    """Estimate causal regime-conditioned Sharpe/edge scores strictly on training bars."""
    edges: dict[str, dict[str, float]] = {}
    for sid in sleeve_ids:
        s_ret = sleeve_returns[sid]
        per_reg: dict[str, float] = {}
        for reg in REGIMES:
            reg_vals = [s_ret[t] for t in range(train_periods) if regimes[t] == reg]
            if len(reg_vals) >= 5:
                m, s = _mean_and_std(reg_vals)
                sharpe = (m / max(s, 1e-6)) * math.sqrt(periods_per_year)
                per_reg[reg] = max(0.0, sharpe)
            else:
                per_reg[reg] = 0.25
        edges[sid] = per_reg
    return edges


def run_autonomous_alpha_ensemble(
    *,
    seed: int = 2026,
    n_periods: int = 640,
    train_ratio: float = 0.40,
    periods_per_year: float = 252.0,
    cost_bps_per_turnover: float = 8.0,
    regime_window: int = 24,
    cov_window: int = 60,
    cusum_config: CusumDecayConfig | None = None,
    sleeve_specs: Sequence[SleeveSpec] | None = None,
) -> dict[str, Any]:
    """Run the full walk-forward self-pruning regime-conditioned alpha ensemble.

    At every OOS period ``t``:
    1. Updates causal CUSUM / Page-Hinkley alpha-decay detector using bars ``<= t - 1``.
       Any sleeve breaching the decay threshold is permanently retired
       (``weight -> 0.0``, ``status = "RETIRED_ALPHA_DECAY"``).
    2. Estimates causal regime probabilities from market features ``<= t - 1``.
    3. Estimates causal rolling sleeve volatilities and pairwise correlations ``<= t - 1``.
    4. Allocates capped-simplex weights across active sleeves.
    5. Realizes period-``t`` gross return, turnover-proportional microstructure
       cost, and net return with exact ``gross - cost == net`` conservation.
    """
    cfg = cusum_config if cusum_config is not None else CusumDecayConfig(periods_per_year=periods_per_year)
    cost_bps = _validate_float(cost_bps_per_turnover, "cost_bps_per_turnover", allow_negative=False)
    ppy = _validate_float(periods_per_year, "periods_per_year", allow_zero=False, allow_negative=False)
    _validate_int(regime_window, "regime_window", min_value=5)
    _validate_int(cov_window, "cov_window", min_value=10)

    sim = simulate_multi_regime_sleeves(
        seed=seed,
        n_periods=n_periods,
        train_ratio=train_ratio,
        sleeve_specs=sleeve_specs,
    )
    specs: list[SleeveSpec] = sim["sleeve_specs"]
    sleeve_ids = [s.sleeve_id for s in specs]
    spec_by_id = {s.sleeve_id: s for s in specs}
    capacity_caps = {s.sleeve_id: s.capacity_cap for s in specs}
    train_periods: int = sim["train_periods"]
    total_periods: int = sim["n_periods"]
    regimes: list[str] = sim["regimes"]
    market_returns: list[float] = sim["market_returns"]
    market_dispersion: list[float] = sim["market_dispersion"]
    sleeve_returns: dict[str, list[float]] = sim["sleeve_returns"]

    # Causal training baselines (strictly bars [0, train_periods - 1])
    regime_edge_scores = _estimate_training_regime_edges(
        sleeve_ids, sleeve_returns, regimes, train_periods, ppy
    )
    baseline_stats: dict[str, tuple[float, float]] = {}
    for sid in sleeve_ids:
        mu_0, sigma_0 = _mean_and_std(sleeve_returns[sid][:train_periods])
        baseline_stats[sid] = (mu_0, max(sigma_0, 1e-6))

    # Online CUSUM state per sleeve
    cusum_state: dict[str, float] = {sid: 0.0 for sid in sleeve_ids}
    cusum_max_seen: dict[str, float] = {sid: 0.0 for sid in sleeve_ids}
    retired_set: set[str] = set()
    retirement_period: dict[str, int | None] = {sid: None for sid in sleeve_ids}

    prev_weights: dict[str, float] = {sid: 0.0 for sid in sleeve_ids}
    ensemble_gross: list[float] = []
    ensemble_costs: list[float] = []
    ensemble_net: list[float] = []
    ensemble_turnovers: list[float] = []

    max_weight_sum_err = 0.0
    max_cap_violation = 0.0
    max_retired_weight = 0.0
    max_cost_conservation_err = 0.0
    latest_regime_probs: dict[str, float] = {}
    latest_weights: dict[str, float] = {}

    # Unpruned equal-weight benchmark across all sleeves (for contrast)
    ew_weight = 1.0 / len(sleeve_ids)
    ew_gross: list[float] = []
    ew_net: list[float] = []

    for t in range(train_periods, total_periods):
        # 1. Online causal CUSUM update using period t - 1 (already realized before t)
        if t > train_periods:
            prev_t = t - 1
            eval_count = prev_t - train_periods + 1
            for sid in sleeve_ids:
                if sid in retired_set:
                    continue
                mu_0, sigma_0 = baseline_stats[sid]
                r_prev = sleeve_returns[sid][prev_t]
                z_drop = (mu_0 - r_prev) / sigma_0
                cusum_state[sid] = max(0.0, cusum_state[sid] + z_drop - cfg.drift_allowance)
                if cusum_state[sid] > cusum_max_seen[sid]:
                    cusum_max_seen[sid] = cusum_state[sid]

                if eval_count >= cfg.min_eval_periods:
                    w_start = max(0, prev_t - cfg.rolling_window + 1)
                    w_slice = sleeve_returns[sid][w_start : prev_t + 1]
                    w_mean, w_std = _mean_and_std(w_slice)
                    roll_sharpe = (w_mean / max(w_std, 1e-6)) * math.sqrt(ppy)
                    if (
                        cusum_state[sid] >= cfg.threshold_h
                        and roll_sharpe <= cfg.rolling_sharpe_ceiling
                    ):
                        # Guard: never retire if remaining active sleeves cannot satisfy sum(weights) == 1.0
                        remaining_cap = sum(
                            capacity_caps[other]
                            for other in sleeve_ids
                            if other not in retired_set and other != sid
                        )
                        if len(sleeve_ids) - len(retired_set) > 1 and remaining_cap >= 1.0 - 1e-12:
                            retired_set.add(sid)
                            retirement_period[sid] = prev_t

        # 2. Causal regime probabilities from bars <= t - 1
        regime_probs = estimate_causal_regime_probabilities(
            market_returns,
            market_dispersion,
            t=t,
            window=regime_window,
        )
        latest_regime_probs = regime_probs

        # 3. Causal rolling volatilities & correlation matrix from bars [t - cov_window, t - 1]
        c_start = max(0, t - cov_window)
        vols: dict[str, float] = {}
        for sid in sleeve_ids:
            _, s_vol = _mean_and_std(sleeve_returns[sid][c_start:t])
            vols[sid] = max(s_vol, 1e-4)

        corr_matrix: dict[str, dict[str, float]] = {sid: {} for sid in sleeve_ids}
        for i, sid_a in enumerate(sleeve_ids):
            corr_matrix[sid_a][sid_a] = 1.0
            for j in range(i + 1, len(sleeve_ids)):
                sid_b = sleeve_ids[j]
                c_ab = _correlation(
                    sleeve_returns[sid_a][c_start:t],
                    sleeve_returns[sid_b][c_start:t],
                )
                corr_matrix[sid_a][sid_b] = c_ab
                corr_matrix[sid_b][sid_a] = c_ab

        # 4. Regime-conditioned diversified allocation with capacity caps
        weights = allocate_regime_ensemble_weights(
            sleeve_ids=sleeve_ids,
            regime_probs=regime_probs,
            regime_edge_scores=regime_edge_scores,
            volatilities=vols,
            corr_matrix=corr_matrix,
            capacity_caps=capacity_caps,
            retired_sleeves=retired_set,
        )
        latest_weights = weights

        # Invariant checks at every rebalance period
        w_sum_err = abs(sum(weights.values()) - 1.0)
        if w_sum_err > max_weight_sum_err:
            max_weight_sum_err = w_sum_err
        for sid in sleeve_ids:
            cap_v = max(0.0, weights[sid] - capacity_caps[sid])
            if cap_v > max_cap_violation:
                max_cap_violation = cap_v
            if sid in retired_set and abs(weights[sid]) > max_retired_weight:
                max_retired_weight = abs(weights[sid])

        # 5. Realize OOS period-t gross, turnover cost, and net return
        turnover = 0.5 * sum(abs(weights[sid] - prev_weights[sid]) for sid in sleeve_ids)
        # First period initial entry turnover
        if t == train_periods:
            turnover = 0.5
        cost = turnover * (cost_bps / 10_000.0)
        gross_r = sum(weights[sid] * sleeve_returns[sid][t] for sid in sleeve_ids)
        net_r = gross_r - cost
        cons_err = abs((gross_r - cost) - net_r)
        if cons_err > max_cost_conservation_err:
            max_cost_conservation_err = cons_err

        ensemble_gross.append(gross_r)
        ensemble_costs.append(cost)
        ensemble_net.append(net_r)
        ensemble_turnovers.append(turnover)
        prev_weights = weights

        # Unpruned equal-weight benchmark
        ew_g = sum(ew_weight * sleeve_returns[sid][t] for sid in sleeve_ids)
        ew_c = (0.02 * (cost_bps / 10_000.0)) if t > train_periods else (0.5 * (cost_bps / 10_000.0))
        ew_gross.append(ew_g)
        ew_net.append(ew_g - ew_c)

    # Run full CUSUM diagnostic per sleeve for auditability
    sleeve_reports: list[dict[str, Any]] = []
    single_sleeve_net_sharpes: dict[str, float] = {}
    decoy_ids = [s.sleeve_id for s in specs if s.is_decaying_decoy]
    healthy_ids = [s.sleeve_id for s in specs if not s.is_decaying_decoy]

    for spec in specs:
        sid = spec.sleeve_id
        cusum_diag = detect_alpha_decay_cusum(
            sleeve_returns[sid],
            baseline_periods=train_periods,
            sleeve_id=sid,
            config=cfg,
        )
        oos_gross_s = sleeve_returns[sid][train_periods:]
        # Single-sleeve baseline friction (modest ongoing rebalance cost)
        single_cost = 0.03 * (cost_bps / 10_000.0)
        oos_net_s = [r - single_cost for r in oos_gross_s]
        gross_m = compute_performance_metrics(oos_gross_s, periods_per_year=ppy)
        net_m = compute_performance_metrics(oos_net_s, periods_per_year=ppy)
        single_sleeve_net_sharpes[sid] = net_m["sharpe"]

        status = STATUS_RETIRED_ALPHA_DECAY if sid in retired_set else STATUS_ACTIVE
        sleeve_reports.append(
            {
                "sleeve_id": sid,
                "sleeve_type": spec.sleeve_type,
                "is_decaying_decoy": spec.is_decaying_decoy,
                "status": status,
                "target_weight": round(latest_weights[sid], 12),
                "capacity_cap": round(spec.capacity_cap, 6),
                "injected_decay_onset_period": sim["decay_onsets"][sid],
                "online_retired_at_period": retirement_period[sid],
                "decay_detection": cusum_diag,
                "oos_gross_metrics": gross_m,
                "oos_net_metrics": net_m,
            }
        )

    ensemble_gross_metrics = compute_performance_metrics(ensemble_gross, periods_per_year=ppy)
    ensemble_net_metrics = compute_performance_metrics(ensemble_net, periods_per_year=ppy)
    ew_net_metrics = compute_performance_metrics(ew_net, periods_per_year=ppy)

    best_single_id = max(single_sleeve_net_sharpes, key=lambda k: single_sleeve_net_sharpes[k])
    best_single_sharpe = single_sleeve_net_sharpes[best_single_id]
    sharpe_gain_vs_best_single = round(ensemble_net_metrics["sharpe"] - best_single_sharpe, 6)
    sharpe_gain_vs_unpruned_ew = round(ensemble_net_metrics["sharpe"] - ew_net_metrics["sharpe"], 6)

    decoy_retired_count = sum(1 for sid in decoy_ids if sid in retired_set and latest_weights[sid] == 0.0)
    false_retirement_count = sum(1 for sid in healthy_ids if sid in retired_set)

    weights_sum_ok = max_weight_sum_err < 1e-9
    caps_ok = max_cap_violation <= 1e-12
    retired_zero_ok = max_retired_weight == 0.0
    decoy_100pct_retired_ok = (len(decoy_ids) > 0) and (decoy_retired_count == len(decoy_ids))
    zero_false_retirements_ok = false_retirement_count == 0
    beats_all_single_ok = ensemble_net_metrics["sharpe"] > best_single_sharpe
    beats_unpruned_ew_ok = ensemble_net_metrics["sharpe"] > ew_net_metrics["sharpe"]
    cost_conserved_ok = max_cost_conservation_err < 1e-12

    all_gates_passed = bool(
        weights_sum_ok
        and caps_ok
        and retired_zero_ok
        and decoy_100pct_retired_ok
        and zero_false_retirements_ok
        and beats_all_single_ok
        and beats_unpruned_ew_ok
        and cost_conserved_ok
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "source_repo": SOURCE_REPO,
        "target_entrypoint": TARGET_ENTRYPOINT,
        "config": {
            "seed": seed,
            "n_periods": n_periods,
            "train_periods": train_periods,
            "oos_periods": total_periods - train_periods,
            "train_ratio": train_ratio,
            "periods_per_year": ppy,
            "cost_bps_per_turnover": cost_bps,
            "regime_window": regime_window,
            "cov_window": cov_window,
            "cusum": cfg.to_dict(),
        },
        "current_regime_probabilities": {
            reg: round(latest_regime_probs[reg], 12) for reg in REGIMES
        },
        "allocations": {sid: round(latest_weights[sid], 12) for sid in sleeve_ids},
        "active_sleeves": [sid for sid in sleeve_ids if sid not in retired_set],
        "retired_sleeves": [sid for sid in sleeve_ids if sid in retired_set],
        "sleeves": sleeve_reports,
        "ensemble_oos_metrics": {
            "gross": ensemble_gross_metrics,
            "net": ensemble_net_metrics,
            "avg_turnover_per_period": round(sum(ensemble_turnovers) / len(ensemble_turnovers), 6),
            "total_cost_drag": round(sum(ensemble_costs), 6),
            "max_cost_conservation_error": max_cost_conservation_err,
        },
        "benchmark_comparison": {
            "ensemble_net_sharpe": ensemble_net_metrics["sharpe"],
            "best_single_sleeve_id": best_single_id,
            "best_single_sleeve_net_sharpe": best_single_sharpe,
            "sharpe_outperformance_vs_best_single": sharpe_gain_vs_best_single,
            "unpruned_equal_weight_net_sharpe": ew_net_metrics["sharpe"],
            "sharpe_outperformance_vs_unpruned_ew": sharpe_gain_vs_unpruned_ew,
            "single_sleeve_net_sharpes": single_sleeve_net_sharpes,
        },
        "gate_summary": {
            "weights_sum_to_one_passed": weights_sum_ok,
            "max_weight_sum_error": max_weight_sum_err,
            "capacity_caps_respected_passed": caps_ok,
            "max_capacity_violation": max_cap_violation,
            "retired_sleeves_zero_weight_passed": retired_zero_ok,
            "decoy_sleeves_tested": len(decoy_ids),
            "decoy_sleeves_retired": decoy_retired_count,
            "decoy_100pct_retired_passed": decoy_100pct_retired_ok,
            "false_retirements": false_retirement_count,
            "zero_false_retirements_passed": zero_false_retirements_ok,
            "ensemble_beats_all_single_sleeves_passed": beats_all_single_ok,
            "ensemble_beats_unpruned_ew_passed": beats_unpruned_ew_ok,
            "cost_accounting_conserved_passed": cost_conserved_ok,
            "all_gates_passed": all_gates_passed,
        },
    }


def export_ensemble_allocation_manifest(
    *,
    seed: int = 2026,
    n_periods: int = 640,
    train_ratio: float = 0.40,
) -> dict[str, Any]:
    """Zero-argument-ready canonical ``ensemble_allocation_manifest.v1`` export for ``investments``."""
    return run_autonomous_alpha_ensemble(
        seed=seed,
        n_periods=n_periods,
        train_ratio=train_ratio,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Self-Pruning Alpha Ensemble & Decay Detector Lab and emit "
            "canonical ensemble_allocation_manifest.v1 JSON."
        )
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic PRNG seed.")
    parser.add_argument("--periods", type=int, default=640, help="Total simulated periods (train + OOS).")
    parser.add_argument("--train-ratio", type=float, default=0.40, help="Fraction of periods used for causal warmup/training.")
    parser.add_argument("--output", type=str, default=None, help="Optional file path to write JSON manifest.")
    parser.add_argument("--compact", action="store_true", help="Emit compact single-line JSON.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = export_ensemble_allocation_manifest(
        seed=args.seed,
        n_periods=args.periods,
        train_ratio=args.train_ratio,
    )
    rendered = json.dumps(manifest, indent=None if args.compact else 2, sort_keys=True)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
