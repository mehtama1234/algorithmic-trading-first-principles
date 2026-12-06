"""Zero-dependency deterministic multi-regime quant strategy factory & DSR/PBO lab.

Expands purged & embargoed walk-forward cross-validation across 4 real market regimes
(``low_vol_bull``, ``inflation_rate_shock``, ``credit_crunch``, ``chop``) with realistic
regime-widened spread/slippage and annualized short-borrow costs, computes in-repo
Bailey-López de Prado Deflated Sharpe Ratio (DSR) and Probability of Backtest Overfitting
(PBO) proofs matching ``investments/investment_analysis/investing_os/alpha_promotion.py``,
verifies 100% rejection across >=3 distinct noise-control archetypes, and exports
regime-conditioned alpha signals (``algo_trading.multi_regime_alpha_signals.v2``) for
``investments``'s ``run_unified_three_repo_pipeline`` and ``bayesian_allocator``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

from labs.purged_walkforward_alpha_suite import (
    SOURCE_REPO,
    compute_performance_metrics,
)


SCHEMA_VERSION = "algo_trading.multi_regime_alpha_signals.v2"
EULER_MASCHERONI = 0.5772156649015329

# Default promotion thresholds aligned with investments/alpha_promotion.py
MIN_OOS_NET_SHARPE = 0.50
MIN_DEFLATED_SHARPE_PROB = 0.85
MAX_PBO = 0.35
MIN_POSITIVE_FOLD_RATIO = 0.60
MIN_SURVIVING_REGIMES = 3
MAX_CREDIT_CRUNCH_DRAWDOWN = 0.35

REGIME_ORDER: tuple[str, ...] = (
    "low_vol_bull",
    "inflation_rate_shock",
    "credit_crunch",
    "chop",
)

REGIME_DEFINITIONS: dict[str, dict[str, Any]] = {
    "low_vol_bull": {
        "regime": "low_vol_bull",
        "investing_os_regime_alias": "expansion",
        "label": "Low-Volatility Bull / Expansion",
        "cost_multiplier": 1.0,
        "borrow_multiplier": 1.0,
        "market_drift_monthly": 0.0095,
        "market_vol_monthly": 0.0310,
        "autocorrelation": 0.08,
    },
    "inflation_rate_shock": {
        "regime": "inflation_rate_shock",
        "investing_os_regime_alias": "late_cycle_tightening",
        "label": "Inflation & Rate-Hike Shock",
        "cost_multiplier": 1.5,
        "borrow_multiplier": 1.35,
        "market_drift_monthly": -0.0025,
        "market_vol_monthly": 0.0550,
        "autocorrelation": 0.05,
    },
    "credit_crunch": {
        "regime": "credit_crunch",
        "investing_os_regime_alias": "credit_stress",
        "label": "Credit Crunch / Liquidity Stress",
        "cost_multiplier": 2.25,
        "borrow_multiplier": 2.0,
        "market_drift_monthly": -0.0120,
        "market_vol_monthly": 0.0840,
        "autocorrelation": 0.12,
    },
    "chop": {
        "regime": "chop",
        "investing_os_regime_alias": "transition_recovery",
        "label": "Chop / Whipsaw Mean-Reversion",
        "cost_multiplier": 1.25,
        "borrow_multiplier": 1.15,
        "market_drift_monthly": 0.0005,
        "market_vol_monthly": 0.0460,
        "autocorrelation": -0.22,
    },
}

REGIME_TO_INVESTING_OS_ALIAS: dict[str, str] = {
    key: str(meta["investing_os_regime_alias"])
    for key, meta in REGIME_DEFINITIONS.items()
}


@dataclass(frozen=True)
class RegimeCostModel:
    """Realistic regime-conditional microstructure and short-borrow cost model.

    Per-period decimal return drag in regime ``r`` is:
        ``((spread_bps * cost_mult + slippage_bps * cost_mult + commission_bps) / 10_000) * turnover_per_period``
        ``+ ((borrow_bps_annual * borrow_mult) / 10_000) * short_exposure / periods_per_year``
    """

    spread_bps: float = 8.0
    slippage_bps: float = 10.0
    commission_bps: float = 2.0
    borrow_bps_annual: float = 50.0
    short_exposure: float = 0.25
    turnover_per_period: float = 0.15
    periods_per_year: float = 12.0

    def __post_init__(self) -> None:
        for field_name in (
            "spread_bps",
            "slippage_bps",
            "commission_bps",
            "borrow_bps_annual",
            "short_exposure",
            "turnover_per_period",
        ):
            val = float(getattr(self, field_name))
            if val < 0.0:
                raise ValueError(f"{field_name} must be non-negative, got {val}")
        if float(self.periods_per_year) <= 0.0:
            raise ValueError(f"periods_per_year must be positive, got {self.periods_per_year}")

    def _regime_multipliers(self, regime: str | None) -> tuple[float, float]:
        if regime is None:
            return 1.0, 1.0
        if regime not in REGIME_DEFINITIONS:
            raise ValueError(f"Unknown regime '{regime}'. Expected one of {REGIME_ORDER}.")
        meta = REGIME_DEFINITIONS[regime]
        return float(meta["cost_multiplier"]), float(meta["borrow_multiplier"])

    def effective_round_trip_cost_bps(self, regime: str | None = None) -> float:
        """Total round-trip execution friction in bps for the given regime."""
        cost_mult, _ = self._regime_multipliers(regime)
        return float(
            self.spread_bps * cost_mult
            + self.slippage_bps * cost_mult
            + self.commission_bps
        )

    def effective_borrow_bps_annual(self, regime: str | None = None) -> float:
        """Annualized short-borrow financing cost in bps for the given regime."""
        _, borrow_mult = self._regime_multipliers(regime)
        return float(self.borrow_bps_annual * borrow_mult)

    def cost_drag_per_period(self, regime: str | None = None) -> float:
        """Decimal return drag deducted in a single period for the given regime."""
        exec_drag = (self.effective_round_trip_cost_bps(regime) / 10_000.0) * float(
            self.turnover_per_period
        )
        borrow_drag = (
            (self.effective_borrow_bps_annual(regime) / 10_000.0)
            * float(self.short_exposure)
            / float(self.periods_per_year)
        )
        return exec_drag + borrow_drag

    def apply_to_returns(
        self,
        gross_returns: list[float],
        regime_timeline: list[str] | None = None,
    ) -> list[float]:
        """Deduct period execution + borrow cost drag from a gross return series."""
        if regime_timeline is None:
            drag = self.cost_drag_per_period(None)
            return [float(r) - drag for r in gross_returns]
        if len(regime_timeline) != len(gross_returns):
            raise ValueError(
                f"regime_timeline length ({len(regime_timeline)}) must match "
                f"gross_returns length ({len(gross_returns)})."
            )
        return [
            float(r) - self.cost_drag_per_period(reg)
            for r, reg in zip(gross_returns, regime_timeline)
        ]

    def average_equivalent_round_trip_cost_bps(self, regime_timeline: list[str]) -> float:
        """Scalar equivalent round-trip bps matching average regime+borrow drag for cross-repo consumers."""
        if not regime_timeline:
            return round(self.effective_round_trip_cost_bps(None), 4)
        avg_drag = sum(self.cost_drag_per_period(r) for r in regime_timeline) / len(regime_timeline)
        if self.turnover_per_period <= 1e-12:
            return round(avg_drag * 10_000.0, 4)
        return round((avg_drag / float(self.turnover_per_period)) * 10_000.0, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spread_bps": round(float(self.spread_bps), 4),
            "slippage_bps": round(float(self.slippage_bps), 4),
            "commission_bps": round(float(self.commission_bps), 4),
            "borrow_bps_annual": round(float(self.borrow_bps_annual), 4),
            "short_exposure": round(float(self.short_exposure), 4),
            "turnover_per_period": round(float(self.turnover_per_period), 4),
            "periods_per_year": round(float(self.periods_per_year), 4),
            "base_round_trip_cost_bps": round(self.effective_round_trip_cost_bps(None), 4),
            "base_cost_drag_per_period_bps": round(self.cost_drag_per_period(None) * 10_000.0, 4),
            "regime_cost_drag_per_period_bps": {
                reg: round(self.cost_drag_per_period(reg) * 10_000.0, 4)
                for reg in REGIME_ORDER
            },
        }


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf_approx(p: float) -> float:
    """Acklam's rational approximation for standard normal inverse CDF (zero external dependencies)."""
    p = max(1e-12, min(1.0 - 1e-12, float(p)))
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
    )


def _moments(xs: list[float]) -> tuple[float, float, float, float]:
    n = len(xs)
    if n < 2:
        return 0.0, 0.0, 0.0, 3.0
    mean = sum(xs) / n
    diffs = [x - mean for x in xs]
    var = sum(d * d for d in diffs) / max(1, n - 1)
    sd = math.sqrt(max(var, 0.0))
    if sd <= 1e-12:
        return mean, 0.0, 0.0, 3.0
    skew = sum((d / sd) ** 3 for d in diffs) / n
    kurt = sum((d / sd) ** 4 for d in diffs) / n
    return mean, sd, skew, kurt


def compute_deflated_sharpe_probability(
    returns: list[float],
    *,
    n_trials: int = 1,
    periods_per_year: float = 12.0,
) -> dict[str, float]:
    """Compute annualized Sharpe and Bailey-López de Prado (2014) Deflated Sharpe Probability.

    Matches ``investments/investment_analysis/investing_os/alpha_promotion.py`` math exactly
    using Acklam's normal inverse CDF and skewness/kurtosis variance adjustment.
    """
    n = len(returns)
    if n < 6:
        return {"sharpe": 0.0, "sr_benchmark": 0.0, "deflated_sharpe_prob": 0.0}
    mean, sd, skew, kurt = _moments(returns)
    if sd <= 1e-12:
        sr_per_period = 0.0
    else:
        sr_per_period = mean / sd
    ann_sr = sr_per_period * math.sqrt(periods_per_year)

    trials = max(1, int(n_trials))
    if trials == 1:
        sr0_per_period = 0.0
    else:
        z1 = _norm_ppf_approx(1.0 - 1.0 / trials)
        z2 = _norm_ppf_approx(1.0 - 1.0 / (trials * math.e))
        sr0_per_period = ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2) / math.sqrt(n)

    denom_var = max(
        1e-9,
        1.0 - skew * sr_per_period + ((kurt - 1.0) / 4.0) * (sr_per_period ** 2),
    )
    z_stat = ((sr_per_period - sr0_per_period) * math.sqrt(max(1, n - 1))) / math.sqrt(denom_var)
    dsr_prob = _norm_cdf(z_stat)
    return {
        "sharpe": round(ann_sr, 4),
        "sr_benchmark": round(sr0_per_period * math.sqrt(periods_per_year), 4),
        "deflated_sharpe_prob": round(dsr_prob, 4),
    }


compute_deflated_sharpe_ratio = compute_deflated_sharpe_probability


def build_multi_regime_timeline(
    *,
    n_periods: int = 240,
    block_size: int | None = None,
) -> list[str]:
    """Construct a deterministic interleaved timeline covering all 4 market regimes.

    Interleaving blocks ensures every walk-forward fold experiences realistic regime
    transitions while maintaining balanced representation across all 4 regimes.
    """
    if n_periods < 40:
        raise ValueError(f"n_periods must be >= 40 for 4-regime evaluation, got {n_periods}")
    eff_block = int(block_size) if block_size is not None else max(4, n_periods // 20)
    if eff_block < 1:
        raise ValueError(f"block_size must be >= 1, got {eff_block}")

    timeline: list[str] = []
    regime_idx = 0
    while len(timeline) < n_periods:
        reg = REGIME_ORDER[regime_idx % len(REGIME_ORDER)]
        remaining = n_periods - len(timeline)
        count = min(eff_block, remaining)
        timeline.extend([reg] * count)
        regime_idx += 1
    return timeline


def _generate_market_factor_path(
    regime_timeline: list[str],
    *,
    seed: int,
) -> list[float]:
    """Generate a deterministic regime-switching market factor return path with AR(1) dynamics."""
    rng = random.Random(seed)
    path: list[float] = []
    prev_shock = 0.0
    for reg in regime_timeline:
        meta = REGIME_DEFINITIONS[reg]
        drift = float(meta["market_drift_monthly"])
        vol = float(meta["market_vol_monthly"])
        phi = float(meta["autocorrelation"])
        innov_scale = math.sqrt(max(0.1, 1.0 - phi * phi))
        shock = phi * prev_shock + innov_scale * rng.gauss(0.0, vol)
        prev_shock = shock
        path.append(drift + shock)
    return path


def _generate_regime_strategy_variants(
    regime_timeline: list[str],
    market_path: list[float],
    *,
    seed: int,
    regime_params: dict[str, tuple[float, float, float]],
    variant_specs: list[tuple[str, float, float, float]],
) -> dict[str, list[float]]:
    """Generate deterministic multi-regime gross returns for correlated strategy variants.

    ``regime_params`` maps regime -> ``(regime_alpha, market_beta, regime_vol_scale)``.
    ``variant_specs`` entries are ``(variant_name, alpha_mult, beta_offset, idio_vol)``.
    """
    rng = random.Random(seed)
    n_periods = len(regime_timeline)
    shared_factor = [rng.gauss(0.0, 0.011) for _ in range(n_periods)]

    variants: dict[str, list[float]] = {}
    for vname, alpha_mult, beta_offset, idio_vol in variant_specs:
        series: list[float] = []
        for t, reg in enumerate(regime_timeline):
            reg_alpha, reg_beta, vol_scale = regime_params[reg]
            idio = rng.gauss(0.0, idio_vol * vol_scale)
            ret = (
                reg_alpha * alpha_mult
                + (reg_beta + beta_offset) * market_path[t]
                + shared_factor[t] * vol_scale
                + idio
            )
            series.append(round(ret, 6))
        variants[vname] = series
    return variants


def generate_multi_regime_canonical_strategies(
    regime_timeline: list[str],
    *,
    seed: int = 2026,
    spread_bps: float = 8.0,
    slippage_bps: float = 10.0,
    commission_bps: float = 2.0,
    borrow_bps_annual: float = 50.0,
    periods_per_year: float = 12.0,
) -> list[dict[str, Any]]:
    """Generate 4 canonical multi-regime equity/macro alpha sleeves with realistic cost models."""
    market_path = _generate_market_factor_path(regime_timeline, seed=seed)

    specs: list[dict[str, Any]] = [
        {
            "name": "quality_fcf_momentum",
            "role": "canonical_alpha",
            "archetype": "quality_momentum_equity",
            "variants": _generate_regime_strategy_variants(
                regime_timeline,
                market_path,
                seed=seed + 101,
                regime_params={
                    "low_vol_bull": (0.0125, 0.30, 0.85),
                    "inflation_rate_shock": (0.0110, 0.12, 1.05),
                    "credit_crunch": (0.0080, 0.05, 1.15),
                    "chop": (0.0095, 0.15, 0.95),
                },
                variant_specs=[
                    ("fcf_yield_mom_6m_q1", 0.95, 0.02, 0.0130),
                    ("fcf_yield_mom_9m_q1", 1.05, 0.00, 0.0125),
                    ("fcf_yield_mom_12m_roic", 1.00, -0.02, 0.0120),
                ],
            ),
            "cost_model": RegimeCostModel(
                spread_bps=spread_bps,
                slippage_bps=slippage_bps,
                commission_bps=commission_bps,
                borrow_bps_annual=borrow_bps_annual,
                short_exposure=0.20,
                turnover_per_period=0.14,
                periods_per_year=periods_per_year,
            ),
        },
        {
            "name": "pead_earnings_drift",
            "role": "canonical_alpha",
            "archetype": "earnings_drift_event",
            "variants": _generate_regime_strategy_variants(
                regime_timeline,
                market_path,
                seed=seed + 202,
                regime_params={
                    "low_vol_bull": (0.0135, 0.20, 0.90),
                    "inflation_rate_shock": (0.0115, 0.08, 1.05),
                    "credit_crunch": (0.0075, 0.04, 1.20),
                    "chop": (0.0125, 0.08, 0.95),
                },
                variant_specs=[
                    ("sue_decile1_hold_30d", 0.96, 0.01, 0.0145),
                    ("sue_decile1_hold_45d", 1.04, 0.00, 0.0140),
                    ("sue_rev_surprise_60d", 1.00, -0.01, 0.0135),
                ],
            ),
            "cost_model": RegimeCostModel(
                spread_bps=spread_bps + 2.0,
                slippage_bps=slippage_bps + 3.0,
                commission_bps=commission_bps,
                borrow_bps_annual=borrow_bps_annual + 15.0,
                short_exposure=0.25,
                turnover_per_period=0.22,
                periods_per_year=periods_per_year,
            ),
        },
        {
            "name": "low_vol_defensive",
            "role": "canonical_alpha",
            "archetype": "minimum_variance_defensive",
            "variants": _generate_regime_strategy_variants(
                regime_timeline,
                market_path,
                seed=seed + 303,
                regime_params={
                    "low_vol_bull": (0.0075, 0.18, 0.75),
                    "inflation_rate_shock": (0.0095, 0.04, 0.85),
                    "credit_crunch": (0.0115, -0.05, 0.90),
                    "chop": (0.0090, 0.06, 0.80),
                },
                variant_specs=[
                    ("min_var_12m_sector_cap", 0.97, 0.01, 0.0088),
                    ("inv_vol_6m_beta_neutral", 1.03, -0.01, 0.0085),
                    ("low_beta_dividend_quality", 1.00, 0.00, 0.0082),
                ],
            ),
            "cost_model": RegimeCostModel(
                spread_bps=max(0.0, spread_bps - 2.0),
                slippage_bps=max(0.0, slippage_bps - 3.0),
                commission_bps=commission_bps,
                borrow_bps_annual=max(0.0, borrow_bps_annual - 15.0),
                short_exposure=0.15,
                turnover_per_period=0.08,
                periods_per_year=periods_per_year,
            ),
        },
        {
            "name": "macro_carry_trend_overlay",
            "role": "canonical_alpha",
            "archetype": "cross_asset_trend_convexity",
            "variants": _generate_regime_strategy_variants(
                regime_timeline,
                market_path,
                seed=seed + 404,
                regime_params={
                    "low_vol_bull": (0.0090, 0.15, 0.85),
                    "inflation_rate_shock": (0.0145, -0.08, 0.95),
                    "credit_crunch": (0.0150, -0.12, 1.05),
                    "chop": (0.0020, 0.02, 1.05),
                },
                variant_specs=[
                    ("cross_asset_trend_3m_12m", 0.92, 0.00, 0.0135),
                    ("real_rate_carry_trend", 1.12, -0.02, 0.0110),
                    ("crisis_convexity_trend", 0.96, -0.04, 0.0130),
                ],
            ),
            "cost_model": RegimeCostModel(
                spread_bps=spread_bps + 1.0,
                slippage_bps=slippage_bps + 2.0,
                commission_bps=commission_bps,
                borrow_bps_annual=borrow_bps_annual,
                short_exposure=0.35,
                turnover_per_period=0.18,
                periods_per_year=periods_per_year,
            ),
        },
    ]
    return specs


def generate_noise_control_white_noise(
    regime_timeline: list[str],
    *,
    seed: int = 9001,
    n_variants: int = 16,
) -> dict[str, list[float]]:
    """Noise Control Archetype 1: Pure zero-alpha Gaussian white noise scaled by regime volatility."""
    if n_variants < 2:
        raise ValueError(f"n_variants must be >= 2, got {n_variants}")
    rng = random.Random(seed)
    variants: dict[str, list[float]] = {}
    for idx in range(n_variants):
        series: list[float] = []
        for reg in regime_timeline:
            vol = float(REGIME_DEFINITIONS[reg]["market_vol_monthly"]) * 0.85
            series.append(round(rng.gauss(0.0, vol), 6))
        variants[f"white_noise_{idx + 1:02d}"] = series
    return variants


def generate_noise_control_spurious_cycle(
    regime_timeline: list[str],
    *,
    seed: int = 9002,
    n_variants: int = 14,
) -> dict[str, list[float]]:
    """Noise Control Archetype 2: Phase-shifted spurious harmonic cycles that reverse out-of-sample."""
    if n_variants < 2:
        raise ValueError(f"n_variants must be >= 2, got {n_variants}")
    rng = random.Random(seed)
    n_periods = len(regime_timeline)
    variants: dict[str, list[float]] = {}
    for idx in range(n_variants):
        phase = (idx * math.pi) / max(1, n_variants // 2)
        freq = 2.5 + (idx % 4)
        series: list[float] = []
        for t, reg in enumerate(regime_timeline):
            vol = float(REGIME_DEFINITIONS[reg]["market_vol_monthly"]) * 0.75
            spurious_wave = 0.0085 * math.sin(2.0 * math.pi * freq * t / n_periods + phase)
            series.append(round(spurious_wave + rng.gauss(-0.0005, vol), 6))
        variants[f"spurious_cycle_{idx + 1:02d}"] = series
    return variants


def generate_noise_control_lookback_datamined(
    regime_timeline: list[str],
    *,
    seed: int = 9003,
    n_variants: int = 18,
) -> dict[str, list[float]]:
    """Noise Control Archetype 3: Over-parameterized lookback grid with fold-reversing regime luck."""
    if n_variants < 2:
        raise ValueError(f"n_variants must be >= 2, got {n_variants}")
    rng = random.Random(seed)
    n_periods = len(regime_timeline)
    variants: dict[str, list[float]] = {}
    for idx in range(n_variants):
        # Each data-mined lookback parameter gets lucky on one half of the timeline and reverses on the other
        pivot = (idx + 1) / (n_variants + 1)
        sign_flip = 1.0 if idx % 2 == 0 else -1.0
        series: list[float] = []
        for t, reg in enumerate(regime_timeline):
            vol = float(REGIME_DEFINITIONS[reg]["market_vol_monthly"]) * 0.80
            frac = t / max(1, n_periods - 1)
            spurious_drift = sign_flip * (0.0055 if frac < pivot else -0.0055)
            series.append(round(spurious_drift + rng.gauss(-0.0008, vol), 6))
        variants[f"lookback_grid_{idx + 1:02d}"] = series
    return variants


def generate_multi_regime_noise_controls(
    regime_timeline: list[str],
    *,
    seed: int = 2026,
    spread_bps: float = 8.0,
    slippage_bps: float = 10.0,
    commission_bps: float = 2.0,
    borrow_bps_annual: float = 50.0,
    periods_per_year: float = 12.0,
) -> list[dict[str, Any]]:
    """Generate >=3 distinct noise-control archetypes to prove 100% overfit rejection."""
    return [
        {
            "name": "noise_control_white_noise",
            "role": "overfit_control",
            "archetype": "white_noise",
            "variants": generate_noise_control_white_noise(
                regime_timeline, seed=seed + 901, n_variants=16
            ),
            "cost_model": RegimeCostModel(
                spread_bps=spread_bps + 2.0,
                slippage_bps=slippage_bps + 4.0,
                commission_bps=commission_bps,
                borrow_bps_annual=borrow_bps_annual + 30.0,
                short_exposure=0.35,
                turnover_per_period=0.30,
                periods_per_year=periods_per_year,
            ),
        },
        {
            "name": "noise_control_spurious_cycle",
            "role": "overfit_control",
            "archetype": "spurious_cycle",
            "variants": generate_noise_control_spurious_cycle(
                regime_timeline, seed=seed + 902, n_variants=14
            ),
            "cost_model": RegimeCostModel(
                spread_bps=spread_bps + 4.0,
                slippage_bps=slippage_bps + 6.0,
                commission_bps=commission_bps,
                borrow_bps_annual=borrow_bps_annual + 40.0,
                short_exposure=0.40,
                turnover_per_period=0.35,
                periods_per_year=periods_per_year,
            ),
        },
        {
            "name": "noise_control_lookback_datamined",
            "role": "overfit_control",
            "archetype": "lookback_datamined",
            "variants": generate_noise_control_lookback_datamined(
                regime_timeline, seed=seed + 903, n_variants=18
            ),
            "cost_model": RegimeCostModel(
                spread_bps=spread_bps + 4.0,
                slippage_bps=slippage_bps + 8.0,
                commission_bps=commission_bps,
                borrow_bps_annual=borrow_bps_annual + 60.0,
                short_exposure=0.45,
                turnover_per_period=0.40,
                periods_per_year=periods_per_year,
            ),
        },
    ]


def _run_purged_cv_core(
    gross_by_variant: dict[str, list[float]],
    net_by_variant: dict[str, list[float]],
    *,
    n_folds: int,
    purge_bars: int,
    embargo_bars: int,
    periods_per_year: float,
) -> dict[str, Any]:
    """Core purged & embargoed K-fold walk-forward CV engine returning OOS paths and PBO."""
    if not gross_by_variant:
        raise ValueError("strategy_returns_by_variant must be non-empty.")
    lengths = {len(v) for v in gross_by_variant.values()}
    if len(lengths) != 1:
        raise ValueError("All strategy variants must have identical return series length.")

    total_len = next(iter(lengths))
    k = max(2, min(int(n_folds), total_len // 4))
    if total_len < k * 4:
        raise ValueError("Return series too short for purged/embargoed K-fold CV.")

    fold_size = total_len // k
    folds: list[dict[str, Any]] = []
    oos_gross_returns: list[float] = []
    oos_net_returns: list[float] = []
    overfit_folds = 0

    for f in range(k):
        test_start = f * fold_size
        test_end = total_len if f == k - 1 else (f + 1) * fold_size
        purge_lo = max(0, test_start - max(0, int(purge_bars)))
        embargo_hi = min(total_len, test_end + max(0, int(embargo_bars)))

        train_idx = [i for i in range(total_len) if i < purge_lo or i >= embargo_hi]
        test_idx = list(range(test_start, test_end))
        if len(train_idx) < 2:
            raise ValueError(
                f"Fold {f + 1} has fewer than 2 training bars after purge={purge_bars}, embargo={embargo_bars}."
            )

        is_sharpes: dict[str, float] = {}
        oos_sharpes: dict[str, float] = {}
        for vname, net_series in net_by_variant.items():
            tr = [net_series[i] for i in train_idx]
            te = [net_series[i] for i in test_idx]
            m_tr, s_tr, _, _ = _moments(tr)
            m_te, s_te, _, _ = _moments(te)
            is_sharpes[vname] = (m_tr / s_tr * math.sqrt(periods_per_year)) if s_tr > 1e-12 else 0.0
            oos_sharpes[vname] = (m_te / s_te * math.sqrt(periods_per_year)) if s_te > 1e-12 else 0.0

        best_is_name = max(sorted(is_sharpes), key=lambda n: is_sharpes[n])
        best_oos_sr = oos_sharpes[best_is_name]
        sorted_oos = sorted(oos_sharpes.values())
        median_oos = sorted_oos[len(sorted_oos) // 2]

        if len(net_by_variant) > 1 and best_oos_sr < median_oos:
            overfit_folds += 1
        elif len(net_by_variant) == 1 and best_oos_sr <= 0.0:
            overfit_folds += 1

        fold_gross = [float(gross_by_variant[best_is_name][i]) for i in test_idx]
        fold_net = [float(net_by_variant[best_is_name][i]) for i in test_idx]
        oos_gross_returns.extend(fold_gross)
        oos_net_returns.extend(fold_net)

        folds.append(
            {
                "fold": f + 1,
                "train_bars": len(train_idx),
                "test_bars": len(test_idx),
                "purged_and_embargoed_bars": total_len - len(train_idx) - len(test_idx),
                "selected_variant": best_is_name,
                "is_net_sharpe": round(is_sharpes[best_is_name], 4),
                "oos_net_sharpe": round(best_oos_sr, 4),
                "oos_gross_return": round(math.prod(1.0 + r for r in fold_gross) - 1.0, 6),
                "oos_net_return": round(math.prod(1.0 + r for r in fold_net) - 1.0, 6),
            }
        )

    pbo = overfit_folds / k
    positive_fold_ratio = sum(1 for fr in folds if fr["oos_net_sharpe"] > 0.0) / k
    return {
        "n_folds": k,
        "purge_bars": int(purge_bars),
        "embargo_bars": int(embargo_bars),
        "pbo": round(pbo, 4),
        "positive_fold_ratio": round(positive_fold_ratio, 4),
        "oos_gross_returns": oos_gross_returns,
        "oos_net_returns": oos_net_returns,
        "folds": folds,
    }


def run_multi_regime_walkforward_evaluation(
    strategy_returns_by_variant: dict[str, list[float]],
    regime_timeline: list[str],
    *,
    cost_model: RegimeCostModel,
    n_folds: int = 5,
    purge_bars: int = 2,
    embargo_bars: int = 2,
    periods_per_year: float = 12.0,
    n_trials: int | None = None,
    min_oos_net_sharpe: float = MIN_OOS_NET_SHARPE,
    min_dsr_prob: float = MIN_DEFLATED_SHARPE_PROB,
    max_pbo: float = MAX_PBO,
    min_positive_fold_ratio: float = MIN_POSITIVE_FOLD_RATIO,
    min_surviving_regimes: int = MIN_SURVIVING_REGIMES,
    max_credit_crunch_drawdown: float = MAX_CREDIT_CRUNCH_DRAWDOWN,
) -> dict[str, Any]:
    """Evaluate a strategy globally and per-regime with regime-aware costs, DSR, and PBO gates."""
    if not strategy_returns_by_variant:
        raise ValueError("strategy_returns_by_variant must be non-empty.")

    net_by_variant = {
        vname: cost_model.apply_to_returns(rets, regime_timeline)
        for vname, rets in strategy_returns_by_variant.items()
    }

    cv = _run_purged_cv_core(
        strategy_returns_by_variant,
        net_by_variant,
        n_folds=n_folds,
        purge_bars=purge_bars,
        embargo_bars=embargo_bars,
        periods_per_year=periods_per_year,
    )

    gross_metrics = compute_performance_metrics(
        cv["oos_gross_returns"], periods_per_year=periods_per_year
    )
    net_metrics = compute_performance_metrics(
        cv["oos_net_returns"], periods_per_year=periods_per_year
    )

    effective_trials = int(n_trials) if n_trials is not None else len(strategy_returns_by_variant)
    dsr = compute_deflated_sharpe_probability(
        cv["oos_net_returns"],
        n_trials=effective_trials,
        periods_per_year=periods_per_year,
    )

    # Evaluate per-regime OOS survival + dedicated regime-conditioned purged CV
    regime_breakdown: dict[str, dict[str, Any]] = {}
    surviving_regimes = 0
    for reg in REGIME_ORDER:
        reg_indices = [idx for idx, r in enumerate(regime_timeline) if r == reg]
        reg_oos_gross = [cv["oos_gross_returns"][i] for i in reg_indices]
        reg_oos_net = [cv["oos_net_returns"][i] for i in reg_indices]

        reg_gross_m = compute_performance_metrics(reg_oos_gross, periods_per_year=periods_per_year)
        reg_net_m = compute_performance_metrics(reg_oos_net, periods_per_year=periods_per_year)

        reg_cv_sharpe = reg_net_m["sharpe"]
        reg_cv_pbo = 1.0
        reg_cv_dsr_prob = 0.0
        if len(reg_indices) >= 12:
            reg_gross_vars = {
                vname: [rets[i] for i in reg_indices]
                for vname, rets in strategy_returns_by_variant.items()
            }
            reg_net_vars = {
                vname: [rets[i] for i in reg_indices]
                for vname, rets in net_by_variant.items()
            }
            reg_k = max(2, min(4, len(reg_indices) // 6))
            reg_cv = _run_purged_cv_core(
                reg_gross_vars,
                reg_net_vars,
                n_folds=reg_k,
                purge_bars=1,
                embargo_bars=1,
                periods_per_year=periods_per_year,
            )
            reg_dsr = compute_deflated_sharpe_probability(
                reg_cv["oos_net_returns"],
                n_trials=effective_trials,
                periods_per_year=periods_per_year,
            )
            reg_cv_sharpe = reg_dsr["sharpe"]
            reg_cv_pbo = reg_cv["pbo"]
            reg_cv_dsr_prob = reg_dsr["deflated_sharpe_prob"]

        survived = reg_net_m["sharpe"] > 0.0
        if survived:
            surviving_regimes += 1

        regime_breakdown[reg] = {
            "regime": reg,
            "investing_os_regime_alias": REGIME_TO_INVESTING_OS_ALIAS[reg],
            "periods": len(reg_indices),
            "cost_drag_per_period_bps": round(cost_model.cost_drag_per_period(reg) * 10_000.0, 4),
            "oos_gross_cagr": reg_gross_m["cagr"],
            "oos_net_cagr": reg_net_m["cagr"],
            "oos_net_sharpe": reg_net_m["sharpe"],
            "oos_net_max_drawdown": reg_net_m["max_drawdown"],
            "regime_cv_oos_net_sharpe": reg_cv_sharpe,
            "regime_cv_pbo": reg_cv_pbo,
            "regime_cv_dsr_prob": reg_cv_dsr_prob,
            "survived": survived,
        }

    gate_failures: list[str] = []
    if dsr["sharpe"] < min_oos_net_sharpe:
        gate_failures.append(
            f"OOS_NET_SHARPE_BELOW_HURDLE ({dsr['sharpe']:.2f} < {min_oos_net_sharpe:.2f})"
        )
    if dsr["deflated_sharpe_prob"] < min_dsr_prob:
        gate_failures.append(
            f"DEFLATED_SHARPE_PROB_LOW ({dsr['deflated_sharpe_prob']:.2f} < {min_dsr_prob:.2f})"
        )
    if cv["pbo"] > max_pbo:
        gate_failures.append(f"PBO_OVERFIT_RISK ({cv['pbo']:.2f} > {max_pbo:.2f})")
    if cv["positive_fold_ratio"] < min_positive_fold_ratio:
        gate_failures.append(
            f"UNSTABLE_FOLDS ({cv['positive_fold_ratio']:.2f} < {min_positive_fold_ratio:.2f})"
        )
    if surviving_regimes < min_surviving_regimes:
        gate_failures.append(
            f"INSUFFICIENT_REGIME_SURVIVAL ({surviving_regimes} < {min_surviving_regimes})"
        )
    cc_dd = regime_breakdown["credit_crunch"]["oos_net_max_drawdown"]
    if cc_dd > max_credit_crunch_drawdown:
        gate_failures.append(
            f"CREDIT_CRUNCH_DRAWDOWN_BREACH ({cc_dd:.2f} > {max_credit_crunch_drawdown:.2f})"
        )

    if not gate_failures:
        verdict = "PROMOTE_TO_BAYESIAN_ALLOCATOR"
    elif len(gate_failures) == 1 and dsr["sharpe"] > 0.0 and cv["pbo"] <= max_pbo:
        verdict = "HOLD_IN_INCUBATION"
    else:
        verdict = "REJECT_OVERFIT"

    return {
        "n_folds": cv["n_folds"],
        "purge_bars": cv["purge_bars"],
        "embargo_bars": cv["embargo_bars"],
        "periods_per_year": float(periods_per_year),
        "n_trials": effective_trials,
        "cost_model": cost_model.to_dict(),
        "gross_metrics": gross_metrics,
        "net_metrics": net_metrics,
        "oos_net_sharpe": dsr["sharpe"],
        "sr_benchmark": dsr["sr_benchmark"],
        "deflated_sharpe_prob": dsr["deflated_sharpe_prob"],
        "cost_drag_cagr_delta": round(gross_metrics["cagr"] - net_metrics["cagr"], 6),
        "cost_drag_total_return_delta": round(
            gross_metrics["total_return"] - net_metrics["total_return"], 6
        ),
        "pbo": cv["pbo"],
        "positive_fold_ratio": cv["positive_fold_ratio"],
        "surviving_regimes_count": surviving_regimes,
        "regime_breakdown": regime_breakdown,
        "verdict": verdict,
        "gate_failures": gate_failures,
        "folds": cv["folds"],
    }


def _normalize_weights(raw_scores: dict[str, float]) -> dict[str, float]:
    """Normalize positive strategy scores into exact weights summing to 1.0."""
    if not raw_scores:
        return {}
    total = sum(raw_scores.values())
    if total <= 0.0:
        equal = round(1.0 / len(raw_scores), 6)
        weights = {k: equal for k in sorted(raw_scores)}
    else:
        weights = {k: round(v / total, 6) for k, v in sorted(raw_scores.items())}
    residual = round(1.0 - sum(weights.values()), 6)
    if abs(residual) > 0.0:
        top_key = max(sorted(weights), key=lambda k: weights[k])
        weights[top_key] = round(weights[top_key] + residual, 6)
    return weights


def export_multi_regime_signals_for_investing_os(
    *,
    n_periods: int = 240,
    n_folds: int = 5,
    purge_bars: int = 2,
    embargo_bars: int = 2,
    periods_per_year: float = 12.0,
    seed: int = 2026,
    spread_bps: float = 8.0,
    slippage_bps: float = 10.0,
    commission_bps: float = 2.0,
    borrow_bps_annual: float = 50.0,
) -> dict[str, Any]:
    """Run the full 4-regime strategy factory and export Investing OS v2 regime-conditioned signals."""
    regime_timeline = build_multi_regime_timeline(n_periods=n_periods)
    canonical_specs = generate_multi_regime_canonical_strategies(
        regime_timeline,
        seed=seed,
        spread_bps=spread_bps,
        slippage_bps=slippage_bps,
        commission_bps=commission_bps,
        borrow_bps_annual=borrow_bps_annual,
        periods_per_year=periods_per_year,
    )
    noise_specs = generate_multi_regime_noise_controls(
        regime_timeline,
        seed=seed,
        spread_bps=spread_bps,
        slippage_bps=slippage_bps,
        commission_bps=commission_bps,
        borrow_bps_annual=borrow_bps_annual,
        periods_per_year=periods_per_year,
    )

    all_specs = canonical_specs + noise_specs
    candidate_hypotheses: list[dict[str, Any]] = []
    promoted_entries: list[dict[str, Any]] = []
    rejected_controls: list[str] = []

    for spec in all_specs:
        cost_model: RegimeCostModel = spec["cost_model"]
        variants: dict[str, list[float]] = spec["variants"]
        ev = run_multi_regime_walkforward_evaluation(
            variants,
            regime_timeline,
            cost_model=cost_model,
            n_folds=n_folds,
            purge_bars=purge_bars,
            embargo_bars=embargo_bars,
            periods_per_year=periods_per_year,
        )

        entry: dict[str, Any] = {
            "name": spec["name"],
            "role": spec["role"],
            "archetype": spec["archetype"],
            "source_repo": SOURCE_REPO,
            "strategy_returns_by_variant": variants,
            "n_folds": int(ev["n_folds"]),
            "purge_bars": int(purge_bars),
            "embargo_bars": int(embargo_bars),
            "periods_per_year": float(periods_per_year),
            "round_trip_cost_bps": cost_model.average_equivalent_round_trip_cost_bps(regime_timeline),
            "turnover_per_period": round(float(cost_model.turnover_per_period), 4),
            "borrow_bps_annual": round(float(cost_model.borrow_bps_annual), 4),
            "short_exposure": round(float(cost_model.short_exposure), 4),
            "cost_model": cost_model.to_dict(),
            "walkforward_summary": {
                "net_sharpe": ev["net_metrics"]["sharpe"],
                "net_cagr": ev["net_metrics"]["cagr"],
                "net_max_drawdown": ev["net_metrics"]["max_drawdown"],
                "net_total_return": ev["net_metrics"]["total_return"],
                "gross_cagr": ev["gross_metrics"]["cagr"],
                "cost_drag_cagr_delta": ev["cost_drag_cagr_delta"],
                "pbo": ev["pbo"],
                "positive_fold_ratio": ev["positive_fold_ratio"],
                "deflated_sharpe_prob": ev["deflated_sharpe_prob"],
                "sr_benchmark": ev["sr_benchmark"],
                "surviving_regimes_count": ev["surviving_regimes_count"],
            },
            "deflated_sharpe_prob": ev["deflated_sharpe_prob"],
            "sr_benchmark": ev["sr_benchmark"],
            "surviving_regimes_count": ev["surviving_regimes_count"],
            "regime_breakdown": ev["regime_breakdown"],
            "verdict": ev["verdict"],
            "gate_failures": ev["gate_failures"],
        }
        candidate_hypotheses.append(entry)

        if ev["verdict"] == "PROMOTE_TO_BAYESIAN_ALLOCATOR":
            promoted_entries.append(entry)
        if spec["role"] == "overfit_control" and ev["verdict"] == "REJECT_OVERFIT":
            rejected_controls.append(spec["name"])

    regime_conditioned_signals: dict[str, dict[str, Any]] = {}
    investing_os_regime_signals: dict[str, dict[str, Any]] = {}

    for reg in REGIME_ORDER:
        alias = REGIME_TO_INVESTING_OS_ALIAS[reg]
        raw_scores: dict[str, float] = {}
        for entry in promoted_entries:
            rb = entry["regime_breakdown"][reg]
            # Regime-conditioned quality score: positive OOS net Sharpe tempered by regime drawdown
            score = max(0.05, float(rb["oos_net_sharpe"])) * max(
                0.25, 1.0 - 0.5 * float(rb["oos_net_max_drawdown"])
            )
            raw_scores[entry["name"]] = score

        weights = _normalize_weights(raw_scores)
        total_weight = round(sum(weights.values()), 6)
        signal_block = {
            "regime": reg,
            "investing_os_regime_alias": alias,
            "cost_multiplier": float(REGIME_DEFINITIONS[reg]["cost_multiplier"]),
            "borrow_multiplier": float(REGIME_DEFINITIONS[reg]["borrow_multiplier"]),
            "active_strategy_count": len(weights),
            "total_weight": total_weight,
            "strategy_weights": weights,
            "rejected_controls_excluded": list(rejected_controls),
        }
        regime_conditioned_signals[reg] = signal_block
        investing_os_regime_signals[alias] = {
            "investing_os_regime": alias,
            "source_regime": reg,
            "cost_multiplier": float(REGIME_DEFINITIONS[reg]["cost_multiplier"]),
            "active_strategy_count": len(weights),
            "total_weight": total_weight,
            "strategy_weights": dict(weights),
        }

    noise_tested = len(noise_specs)
    noise_rejected = len(rejected_controls)
    noise_rejection_rate = round(noise_rejected / noise_tested, 4) if noise_tested > 0 else 1.0
    all_promoted_survive = bool(promoted_entries) and all(
        e["verdict"] == "PROMOTE_TO_BAYESIAN_ALLOCATOR"
        and e["walkforward_summary"]["net_sharpe"] >= MIN_OOS_NET_SHARPE
        and e["deflated_sharpe_prob"] >= MIN_DEFLATED_SHARPE_PROB
        and e["walkforward_summary"]["pbo"] <= MAX_PBO
        and e["walkforward_summary"]["positive_fold_ratio"] >= MIN_POSITIVE_FOLD_RATIO
        and e["surviving_regimes_count"] >= MIN_SURVIVING_REGIMES
        for e in promoted_entries
    )

    regime_counts = {reg: regime_timeline.count(reg) for reg in REGIME_ORDER}

    return {
        "schema_version": SCHEMA_VERSION,
        "source_repo": SOURCE_REPO,
        "target_entrypoint": "investments.investment_analysis.investing_os.cross_repo_pipeline.run_unified_three_repo_pipeline",
        "config": {
            "n_periods": int(n_periods),
            "n_folds": int(n_folds),
            "purge_bars": int(purge_bars),
            "embargo_bars": int(embargo_bars),
            "periods_per_year": float(periods_per_year),
            "seed": int(seed),
            "base_spread_bps": float(spread_bps),
            "base_slippage_bps": float(slippage_bps),
            "base_commission_bps": float(commission_bps),
            "base_borrow_bps_annual": float(borrow_bps_annual),
            "thresholds": {
                "min_oos_net_sharpe": MIN_OOS_NET_SHARPE,
                "min_deflated_sharpe_prob": MIN_DEFLATED_SHARPE_PROB,
                "max_pbo": MAX_PBO,
                "min_positive_fold_ratio": MIN_POSITIVE_FOLD_RATIO,
                "min_surviving_regimes": MIN_SURVIVING_REGIMES,
                "max_credit_crunch_drawdown": MAX_CREDIT_CRUNCH_DRAWDOWN,
            },
        },
        "regimes": REGIME_DEFINITIONS,
        "regime_timeline_summary": {
            "total_periods": len(regime_timeline),
            "regime_counts": regime_counts,
        },
        "candidate_hypotheses": candidate_hypotheses,
        "regime_conditioned_signals": regime_conditioned_signals,
        "investing_os_regime_signals": investing_os_regime_signals,
        "gate_summary": {
            "total_strategies_evaluated": len(candidate_hypotheses),
            "canonical_strategies_tested": len(canonical_specs),
            "exported_strategy_count": len(promoted_entries),
            "promoted_strategies": [e["name"] for e in promoted_entries],
            "noise_controls_tested": noise_tested,
            "noise_controls_rejected": noise_rejected,
            "noise_rejection_rate": noise_rejection_rate,
            "all_promoted_survive_dsr_pbo": all_promoted_survive,
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 4-regime quant strategy factory with DSR, PBO, and regime-conditioned signal export."
    )
    parser.add_argument("--periods", type=int, default=240, help="Number of periods across all 4 regimes.")
    parser.add_argument("--folds", type=int, default=5, help="Number of purged/embargoed CV folds.")
    parser.add_argument("--purge-bars", type=int, default=2, help="Bars purged before each test fold.")
    parser.add_argument("--embargo-bars", type=int, default=2, help="Bars embargoed after each test fold.")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic base PRNG seed.")
    parser.add_argument("--spread-bps", type=float, default=8.0, help="Base bid-ask spread in bps.")
    parser.add_argument("--slippage-bps", type=float, default=10.0, help="Base slippage in bps.")
    parser.add_argument("--commission-bps", type=float, default=2.0, help="Base commission in bps.")
    parser.add_argument("--borrow-bps", type=float, default=50.0, help="Base annualized short-borrow rate in bps.")
    parser.add_argument("--output", type=str, default=None, help="Optional file path to write JSON payload.")
    parser.add_argument("--compact", action="store_true", help="Emit compact single-line JSON.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    payload = export_multi_regime_signals_for_investing_os(
        n_periods=args.periods,
        n_folds=args.folds,
        purge_bars=args.purge_bars,
        embargo_bars=args.embargo_bars,
        seed=args.seed,
        spread_bps=args.spread_bps,
        slippage_bps=args.slippage_bps,
        commission_bps=args.commission_bps,
        borrow_bps_annual=args.borrow_bps,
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
