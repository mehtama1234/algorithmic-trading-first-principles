"""Zero-dependency deterministic purged/embargoed walk-forward alpha & microstructure cost-drag lab.

Generates reproducible return series for three canonical equity alpha sleeves plus an
overfit noise control, applies explicit spread + slippage + commission microstructure
cost drag, evaluates out-of-sample performance under purged & embargoed K-fold walk-forward
cross-validation, and exports a JSON-serializable payload formatted directly for
``investments``'s ``run_unified_three_repo_pipeline(candidate_hypotheses=...)``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import random
from typing import Any


SOURCE_REPO = "algorithmic-trading-first-principles"
SCHEMA_VERSION = "algo_trading.purged_walkforward_alpha_suite.v1"


@dataclass(frozen=True)
class MicrostructureCostModel:
    """Explicit per-trade microstructure friction model in basis points.

    Attributes:
        spread_bps: Effective bid-ask half/full round-trip spread cost in bps.
        slippage_bps: Market impact and adverse selection slippage in bps.
        commission_bps: Explicit brokerage, clearing, and exchange fees in bps.
        turnover_per_period: Fraction of portfolio turned over per rebalance period.
    """

    spread_bps: float = 8.0
    slippage_bps: float = 10.0
    commission_bps: float = 2.0
    turnover_per_period: float = 0.15

    def __post_init__(self) -> None:
        for field_name in ("spread_bps", "slippage_bps", "commission_bps", "turnover_per_period"):
            val = float(getattr(self, field_name))
            if val < 0.0:
                raise ValueError(f"{field_name} must be non-negative, got {val}")

    @property
    def round_trip_cost_bps(self) -> float:
        """Total round-trip execution friction in basis points."""
        return float(self.spread_bps + self.slippage_bps + self.commission_bps)

    @property
    def cost_drag_per_period(self) -> float:
        """Decimal return drag deducted each rebalance period."""
        return (self.round_trip_cost_bps / 10_000.0) * float(self.turnover_per_period)

    def apply_to_returns(self, gross_returns: list[float]) -> list[float]:
        """Deduct period microstructure cost drag from a gross return series."""
        drag = self.cost_drag_per_period
        return [float(r) - drag for r in gross_returns]

    def to_dict(self) -> dict[str, float]:
        return {
            "spread_bps": round(float(self.spread_bps), 4),
            "slippage_bps": round(float(self.slippage_bps), 4),
            "commission_bps": round(float(self.commission_bps), 4),
            "round_trip_cost_bps": round(self.round_trip_cost_bps, 4),
            "turnover_per_period": round(float(self.turnover_per_period), 4),
            "cost_drag_per_period_bps": round(self.cost_drag_per_period * 10_000.0, 4),
        }


def _mean_and_std(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    mean = sum(xs) / n
    if n < 2:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    return mean, math.sqrt(max(var, 0.0))


def compute_performance_metrics(
    returns: list[float],
    *,
    periods_per_year: float = 12.0,
) -> dict[str, float]:
    """Compute annualized Sharpe, CAGR, volatility, total return, and max drawdown.

    ``max_drawdown`` is reported as a non-negative peak-to-trough loss fraction in [0, 1].
    """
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

    mean, sd = _mean_and_std(returns)
    ann_vol = sd * math.sqrt(periods_per_year)
    sharpe = (mean / sd * math.sqrt(periods_per_year)) if sd > 1e-12 else 0.0

    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    wiped_out = False
    for r in returns:
        step = 1.0 + float(r)
        if step <= 0.0:
            equity = 0.0
            max_dd = 1.0
            wiped_out = True
            break
        equity *= step
        if equity > peak:
            peak = equity
        dd = (peak - equity) / peak if peak > 0.0 else 0.0
        if dd > max_dd:
            max_dd = dd

    total_return = equity - 1.0
    if wiped_out or equity <= 0.0:
        cagr = -1.0
    else:
        cagr = (equity ** (periods_per_year / n)) - 1.0

    return {
        "periods": n,
        "mean_period_return": round(mean, 6),
        "annualized_volatility": round(ann_vol, 6),
        "sharpe": round(sharpe, 4),
        "cagr": round(cagr, 6),
        "total_return": round(total_return, 6),
        "max_drawdown": round(max_dd, 6),
    }


def _generate_factor_variants(
    *,
    n_periods: int,
    seed: int,
    variant_specs: list[tuple[str, float, float, float]],
    shared_vol: float,
    regime_cycle_periods: float,
    regime_amplitude: float,
) -> dict[str, list[float]]:
    """Generate deterministic gross return series for correlated strategy variants.

    Each entry in ``variant_specs`` is ``(variant_name, base_drift, factor_loading, idio_vol)``.
    """
    if n_periods < 20:
        raise ValueError(f"n_periods must be >= 20, got {n_periods}")

    rng = random.Random(seed)
    shared_shocks = [rng.gauss(0.0, shared_vol) for _ in range(n_periods)]
    regime_wave = [
        regime_amplitude * math.sin(2.0 * math.pi * t / regime_cycle_periods)
        for t in range(n_periods)
    ]

    variants: dict[str, list[float]] = {}
    for variant_name, base_drift, factor_loading, idio_vol in variant_specs:
        series: list[float] = []
        for t in range(n_periods):
            idio = rng.gauss(0.0, idio_vol)
            ret = base_drift + factor_loading * (shared_shocks[t] + regime_wave[t]) + idio
            series.append(round(ret, 6))
        variants[variant_name] = series
    return variants


def generate_quality_fcf_momentum_returns(
    *,
    n_periods: int = 120,
    seed: int = 101,
) -> dict[str, list[float]]:
    """Canonical Strategy 1: Quality Free-Cash-Flow Yield + 6-12M Momentum sleeve."""
    return _generate_factor_variants(
        n_periods=n_periods,
        seed=seed,
        variant_specs=[
            ("fcf_yield_mom_6m_q1", 0.0115, 0.85, 0.0145),
            ("fcf_yield_mom_9m_q1", 0.0125, 0.90, 0.0135),
            ("fcf_yield_mom_12m_roic", 0.0120, 0.80, 0.0130),
        ],
        shared_vol=0.0180,
        regime_cycle_periods=36.0,
        regime_amplitude=0.0025,
    )


def generate_pead_earnings_drift_returns(
    *,
    n_periods: int = 120,
    seed: int = 202,
) -> dict[str, list[float]]:
    """Canonical Strategy 2: Post-Earnings Announcement Drift (PEAD) sleeve."""
    return _generate_factor_variants(
        n_periods=n_periods,
        seed=seed,
        variant_specs=[
            ("sue_decile1_hold_30d", 0.0135, 0.80, 0.0160),
            ("sue_decile1_hold_45d", 0.0145, 0.85, 0.0155),
            ("sue_rev_surprise_60d", 0.0130, 0.75, 0.0150),
        ],
        shared_vol=0.0195,
        regime_cycle_periods=24.0,
        regime_amplitude=0.0030,
    )


def generate_low_vol_defensive_returns(
    *,
    n_periods: int = 120,
    seed: int = 303,
) -> dict[str, list[float]]:
    """Canonical Strategy 3: Low-Volatility Defensive / Minimum-Variance sleeve."""
    return _generate_factor_variants(
        n_periods=n_periods,
        seed=seed,
        variant_specs=[
            ("min_var_12m_sector_cap", 0.0085, 0.70, 0.0095),
            ("inv_vol_6m_beta_neutral", 0.0092, 0.75, 0.0090),
            ("low_beta_dividend_quality", 0.0088, 0.65, 0.0088),
        ],
        shared_vol=0.0125,
        regime_cycle_periods=48.0,
        regime_amplitude=0.0018,
    )


def generate_overfit_noise_control_returns(
    *,
    n_periods: int = 120,
    seed: int = 404,
    n_variants: int = 12,
) -> dict[str, list[float]]:
    """Control Strategy: Overfit pure-noise / regime-reversing data-mined variants.

    Designed with zero true alpha and mild fold-level mean reversion so in-sample
    hyperparameter selection picks lucky noise that fails out-of-sample under
    purged/embargoed walk-forward validation.
    """
    if n_periods < 20:
        raise ValueError(f"n_periods must be >= 20, got {n_periods}")
    if n_variants < 2:
        raise ValueError(f"n_variants must be >= 2, got {n_variants}")

    rng = random.Random(seed)
    variants: dict[str, list[float]] = {}
    for idx in range(n_variants):
        # Assign opposite phase per variant so in-sample lucky waves reverse out-of-sample.
        phase = (idx * math.pi) / max(1, n_variants // 2)
        freq = 2.0 + (idx % 3)
        series: list[float] = []
        for t in range(n_periods):
            spurious_cycle = 0.0075 * math.sin(2.0 * math.pi * freq * t / n_periods + phase)
            noise = rng.gauss(-0.0005, 0.0320)
            series.append(round(spurious_cycle + noise, 6))
        variants[f"noise_grid_{idx + 1:02d}"] = series
    return variants


def run_purged_walkforward_evaluation(
    strategy_returns_by_variant: dict[str, list[float]],
    *,
    cost_model: MicrostructureCostModel,
    n_folds: int = 5,
    purge_bars: int = 2,
    embargo_bars: int = 2,
    periods_per_year: float = 12.0,
) -> dict[str, Any]:
    """Run purged & embargoed K-fold walk-forward evaluation with microstructure cost drag.

    For each fold:
    1. Deducts ``cost_model`` from gross returns to obtain net returns per variant.
    2. Purges ``purge_bars`` immediately before the test fold and embargoes ``embargo_bars``
       immediately after the test fold from the training set to prevent label leakage.
    3. Selects the highest in-sample net Sharpe variant on ``train_idx`` and records its
       out-of-sample gross and net returns on ``test_idx``.
    4. Tracks Probability of Backtest Overfitting (PBO) as the fraction of folds where
       the in-sample winner underperforms the cross-variant median out-of-sample Sharpe.
    """
    if not strategy_returns_by_variant:
        raise ValueError("strategy_returns_by_variant must be non-empty.")

    lengths = {len(v) for v in strategy_returns_by_variant.values()}
    if len(lengths) != 1:
        raise ValueError("All strategy variants must have identical return series length.")

    total_len = next(iter(lengths))
    k = max(2, min(int(n_folds), total_len // 4))
    if total_len < k * 4:
        raise ValueError("Return series too short for purged/embargoed K-fold CV.")

    net_by_variant = {
        vname: cost_model.apply_to_returns(rets)
        for vname, rets in strategy_returns_by_variant.items()
    }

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
            m_tr, s_tr = _mean_and_std(tr)
            m_te, s_te = _mean_and_std(te)
            is_sharpes[vname] = (m_tr / s_tr * math.sqrt(periods_per_year)) if s_tr > 1e-12 else 0.0
            oos_sharpes[vname] = (m_te / s_te * math.sqrt(periods_per_year)) if s_te > 1e-12 else 0.0

        # Deterministic tie-breaking by variant name
        best_is_name = max(sorted(is_sharpes), key=lambda n: is_sharpes[n])
        best_oos_sr = oos_sharpes[best_is_name]
        sorted_oos = sorted(oos_sharpes.values())
        median_oos = sorted_oos[len(sorted_oos) // 2]

        if len(net_by_variant) > 1 and best_oos_sr < median_oos:
            overfit_folds += 1
        elif len(net_by_variant) == 1 and best_oos_sr <= 0.0:
            overfit_folds += 1

        fold_gross = [float(strategy_returns_by_variant[best_is_name][i]) for i in test_idx]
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

    gross_metrics = compute_performance_metrics(oos_gross_returns, periods_per_year=periods_per_year)
    net_metrics = compute_performance_metrics(oos_net_returns, periods_per_year=periods_per_year)
    pbo = overfit_folds / k
    positive_fold_ratio = sum(1 for fr in folds if fr["oos_net_sharpe"] > 0.0) / k

    return {
        "n_folds": k,
        "purge_bars": int(purge_bars),
        "embargo_bars": int(embargo_bars),
        "periods_per_year": float(periods_per_year),
        "cost_model": cost_model.to_dict(),
        "gross_metrics": gross_metrics,
        "net_metrics": net_metrics,
        "cost_drag_cagr_delta": round(gross_metrics["cagr"] - net_metrics["cagr"], 6),
        "cost_drag_total_return_delta": round(
            gross_metrics["total_return"] - net_metrics["total_return"], 6
        ),
        "pbo": round(pbo, 4),
        "positive_fold_ratio": round(positive_fold_ratio, 4),
        "folds": folds,
    }


def export_alpha_candidates_for_investing_os(
    *,
    n_periods: int = 120,
    n_folds: int = 5,
    purge_bars: int = 2,
    embargo_bars: int = 2,
    periods_per_year: float = 12.0,
    seed: int = 2026,
    spread_bps: float = 8.0,
    slippage_bps: float = 10.0,
    commission_bps: float = 2.0,
) -> dict[str, Any]:
    """Build and evaluate all 3 canonical alpha sleeves + overfit noise control.

    Returns a clean JSON-serializable payload whose ``candidate_hypotheses`` list can be
    passed directly into ``investments``'s
    ``run_unified_three_repo_pipeline(candidate_hypotheses=payload["candidate_hypotheses"])``.
    """
    strategy_specs: list[tuple[str, str, dict[str, list[float]], MicrostructureCostModel]] = [
        (
            "quality_fcf_momentum",
            "canonical_alpha",
            generate_quality_fcf_momentum_returns(n_periods=n_periods, seed=seed + 1),
            MicrostructureCostModel(
                spread_bps=spread_bps,
                slippage_bps=slippage_bps,
                commission_bps=commission_bps,
                turnover_per_period=0.14,
            ),
        ),
        (
            "pead_earnings_drift",
            "canonical_alpha",
            generate_pead_earnings_drift_returns(n_periods=n_periods, seed=seed + 2),
            MicrostructureCostModel(
                spread_bps=spread_bps + 2.0,
                slippage_bps=slippage_bps + 4.0,
                commission_bps=commission_bps,
                turnover_per_period=0.28,
            ),
        ),
        (
            "low_vol_defensive",
            "canonical_alpha",
            generate_low_vol_defensive_returns(n_periods=n_periods, seed=seed + 3),
            MicrostructureCostModel(
                spread_bps=max(0.0, spread_bps - 2.0),
                slippage_bps=max(0.0, slippage_bps - 3.0),
                commission_bps=commission_bps,
                turnover_per_period=0.08,
            ),
        ),
        (
            "overfit_noise_control",
            "overfit_control",
            generate_overfit_noise_control_returns(n_periods=n_periods, seed=seed + 4),
            MicrostructureCostModel(
                spread_bps=spread_bps + 4.0,
                slippage_bps=slippage_bps + 6.0,
                commission_bps=commission_bps,
                turnover_per_period=0.35,
            ),
        ),
    ]

    candidate_hypotheses: list[dict[str, Any]] = []
    for name, role, variants, cost_model in strategy_specs:
        wf = run_purged_walkforward_evaluation(
            variants,
            cost_model=cost_model,
            n_folds=n_folds,
            purge_bars=purge_bars,
            embargo_bars=embargo_bars,
            periods_per_year=periods_per_year,
        )
        candidate_hypotheses.append(
            {
                "name": name,
                "role": role,
                "source_repo": SOURCE_REPO,
                "strategy_returns_by_variant": variants,
                "n_folds": int(n_folds),
                "purge_bars": int(purge_bars),
                "embargo_bars": int(embargo_bars),
                "periods_per_year": float(periods_per_year),
                "round_trip_cost_bps": round(cost_model.round_trip_cost_bps, 4),
                "turnover_per_period": round(cost_model.turnover_per_period, 4),
                "cost_model": cost_model.to_dict(),
                "walkforward_summary": {
                    "net_sharpe": wf["net_metrics"]["sharpe"],
                    "net_cagr": wf["net_metrics"]["cagr"],
                    "net_max_drawdown": wf["net_metrics"]["max_drawdown"],
                    "net_total_return": wf["net_metrics"]["total_return"],
                    "gross_cagr": wf["gross_metrics"]["cagr"],
                    "cost_drag_cagr_delta": wf["cost_drag_cagr_delta"],
                    "pbo": wf["pbo"],
                    "positive_fold_ratio": wf["positive_fold_ratio"],
                },
            }
        )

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
        },
        "candidate_hypotheses": candidate_hypotheses,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the purged/embargoed walk-forward alpha & microstructure cost-drag lab."
    )
    parser.add_argument("--periods", type=int, default=120, help="Number of periods per series.")
    parser.add_argument("--folds", type=int, default=5, help="Number of purged/embargoed CV folds.")
    parser.add_argument("--purge-bars", type=int, default=2, help="Bars purged before each test fold.")
    parser.add_argument("--embargo-bars", type=int, default=2, help="Bars embargoed after each test fold.")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic base PRNG seed.")
    parser.add_argument("--spread-bps", type=float, default=8.0, help="Base bid-ask spread in bps.")
    parser.add_argument("--slippage-bps", type=float, default=10.0, help="Base slippage in bps.")
    parser.add_argument("--commission-bps", type=float, default=2.0, help="Base commission in bps.")
    parser.add_argument("--compact", action="store_true", help="Emit compact single-line JSON.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    payload = export_alpha_candidates_for_investing_os(
        n_periods=args.periods,
        n_folds=args.folds,
        purge_bars=args.purge_bars,
        embargo_bars=args.embargo_bars,
        seed=args.seed,
        spread_bps=args.spread_bps,
        slippage_bps=args.slippage_bps,
        commission_bps=args.commission_bps,
    )
    print(json.dumps(payload, indent=None if args.compact else 2, sort_keys=True))


if __name__ == "__main__":
    main()
