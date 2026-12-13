"""Zero-dependency deterministic Order-Book Microstructure, VPIN Toxicity & SOR Lab.

Implements a pure-Python stdlib multi-venue limit-order-book simulator,
Volume-Synchronized Probability of Informed Trading (VPIN) toxicity estimator,
and adaptive Smart Order Router (SOR) with canonical
``sor_microstructure_manifest.v1`` export for direct consumption by
``investments``:

1. Multi-Venue Limit-Order-Book Simulator (``simulate_multi_venue_orderbook``):
   Models three distinct US-equity-style execution venues across deterministic
   ``calm_balanced``, ``toxic_informed_burst``, and ``post_burst_recovery``
   microstructure regimes:
   - ``LIT_PRIMARY``: Multi-level continuous lit limit-order book with maker
     rebate / taker fee schedule, immediate sweep certainty, book-walk slippage,
     and full adverse selection exposure during toxic-flow bursts.
   - ``MIDPOINT_DARK``: Non-displayed midpoint crossing venue with zero spread
     crossing cost, low fee, minimal permanent market impact, and liquidity that
     is abundant in calm flow but contracts during toxic bursts.
   - ``IEX_SPEEDBUMP``: 350-microsecond speed-bump / Crumbling-Quote-Indicator
     (CQI) protected venue that shields resting/pegged liquidity against latency
     arbitrage and toxic adverse selection.

2. VPIN Toxicity Estimator (``compute_vpin_series``):
   Implements exact volume-bucketed Easley, Lopez de Prado & O'Hara (2012) VPIN
   with fractional trade splitting so total volume is conserved across buckets:
       VPIN_k = (1 / n) * sum_{tau=k-n+1}^{k} |V_tau^B - V_tau^S| / V
   Strictly bounded in ``[0.0, 1.0]``, strictly causal at every step ``t``
   (zero look-ahead), and deterministically detects informed-flow toxicity
   spikes (``max_vpin_toxic > max_vpin_calm``).

3. Adaptive Smart Order Router Comparison (``run_sor_execution_comparison``):
   Evaluates three parent-order execution engines on identical exogenous market
   tapes (with independent endogenous permanent-impact tracking):
   - ``naive_market_sweep``: Aggressive full-size lit sweep at arrival.
   - ``static_twap``: Uniform lit-only time-weighted slicing across all steps.
   - ``vpin_adaptive_sor``: Strictly causal VPIN-conditioned router that shifts
     to ``MIDPOINT_DARK`` and passive/pegged liquidity during calm flow and
     throttles lit exposure / defends via ``IEX_SPEEDBUMP`` during VPIN spikes.

4. Conservation & Canonical Manifest Export (``export_sor_microstructure_manifest``):
   Proves exact integer share-fill conservation (``sum(venue_fills) == target_shares``)
   across every strategy, proves positive implementation-shortfall savings of
   VPIN-Adaptive SOR vs. Naive Market Sweep (``sor_is_bps < naive_is_bps``) and
   Static TWAP (``sor_is_bps < twap_is_bps``), and emits
   ``sor_microstructure_manifest.v1`` JSON (CLI ``--compact`` supported).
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
SCHEMA_VERSION = "sor_microstructure_manifest.v1"
TARGET_ENTRYPOINT = (
    "investments.investment_analysis.investing_os.cross_repo_pipeline."
    "run_unified_three_repo_pipeline"
)

VENUE_LIT_PRIMARY = "LIT_PRIMARY"
VENUE_MIDPOINT_DARK = "MIDPOINT_DARK"
VENUE_IEX_SPEEDBUMP = "IEX_SPEEDBUMP"

VENUES: tuple[str, ...] = (
    VENUE_LIT_PRIMARY,
    VENUE_MIDPOINT_DARK,
    VENUE_IEX_SPEEDBUMP,
)

REGIME_CALM = "calm_balanced"
REGIME_TOXIC = "toxic_informed_burst"
REGIME_RECOVERY = "post_burst_recovery"

VALID_SIDES: tuple[str, ...] = ("BUY", "SELL")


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


def _validate_side(side: Any) -> str:
    if not isinstance(side, str) or side.upper() not in VALID_SIDES:
        raise ValueError(f"side must be one of {VALID_SIDES} (got {side!r}).")
    return side.upper()


# ---------------------------------------------------------------------------
# Venue Specifications & Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VenueSpec:
    """Static microstructure parameters for a trading venue."""

    venue_id: str
    display_name: str
    taker_fee_bps: float
    maker_rebate_bps: float
    speedbump_us: int
    adverse_selection_multiplier: float
    permanent_impact_bps_per_10k: float
    book_levels: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "venue_id": self.venue_id,
            "display_name": self.display_name,
            "taker_fee_bps": self.taker_fee_bps,
            "maker_rebate_bps": self.maker_rebate_bps,
            "speedbump_us": self.speedbump_us,
            "adverse_selection_multiplier": self.adverse_selection_multiplier,
            "permanent_impact_bps_per_10k": self.permanent_impact_bps_per_10k,
            "book_levels": self.book_levels,
        }


def default_venue_specs() -> dict[str, VenueSpec]:
    """Return canonical venue specifications for the 3-venue SOR simulator."""
    return {
        VENUE_LIT_PRIMARY: VenueSpec(
            venue_id=VENUE_LIT_PRIMARY,
            display_name="Primary Lit Continuous LOB",
            taker_fee_bps=3.0,
            maker_rebate_bps=-1.5,
            speedbump_us=0,
            adverse_selection_multiplier=1.0,
            permanent_impact_bps_per_10k=3.6,
            book_levels=8,
        ),
        VENUE_MIDPOINT_DARK: VenueSpec(
            venue_id=VENUE_MIDPOINT_DARK,
            display_name="Midpoint Non-Displayed Dark Pool",
            taker_fee_bps=0.5,
            maker_rebate_bps=0.5,
            speedbump_us=0,
            adverse_selection_multiplier=0.30,
            permanent_impact_bps_per_10k=0.35,
            book_levels=1,
        ),
        VENUE_IEX_SPEEDBUMP: VenueSpec(
            venue_id=VENUE_IEX_SPEEDBUMP,
            display_name="IEX 350us Speed-Bump Protected Venue",
            taker_fee_bps=0.9,
            maker_rebate_bps=0.0,
            speedbump_us=350,
            adverse_selection_multiplier=0.20,
            permanent_impact_bps_per_10k=0.85,
            book_levels=3,
        ),
    }


@dataclass(frozen=True)
class OrderBookStep:
    """Single time-step multi-venue LOB snapshot and market trade flow."""

    step: int
    regime: str
    mid_price: float
    half_spread: float
    lit_bids: tuple[tuple[float, int], ...]
    lit_asks: tuple[tuple[float, int], ...]
    dark_midpoint_liquidity: int
    iex_protected_liquidity: int
    market_buy_volume: float
    market_sell_volume: float
    base_adverse_selection_bps: float

    @property
    def best_bid(self) -> float:
        return self.lit_bids[0][0]

    @property
    def best_ask(self) -> float:
        return self.lit_asks[0][0]

    @property
    def spread_bps(self) -> float:
        return ((self.best_ask - self.best_bid) / self.mid_price) * 10_000.0


# ---------------------------------------------------------------------------
# 1. Multi-Venue Limit-Order-Book Simulator
# ---------------------------------------------------------------------------


def default_toxic_windows(n_steps: int) -> tuple[tuple[int, int], ...]:
    """Return two deterministic toxic-flow burst windows scaled to ``n_steps``."""
    n = _validate_int(n_steps, "n_steps", min_value=24)
    w1_start = max(6, int(round(0.24 * n)))
    w1_end = min(n - 10, max(w1_start + 4, int(round(0.38 * n))))
    w2_start = max(w1_end + 6, int(round(0.62 * n)))
    w2_end = min(n - 4, max(w2_start + 4, int(round(0.76 * n))))
    return ((w1_start, w1_end), (w2_start, w2_end))


def simulate_multi_venue_orderbook(
    *,
    seed: int = 2026,
    n_steps: int = 240,
    initial_mid: float = 100.0,
    tick_size: float = 0.01,
    toxic_windows: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Simulate a deterministic multi-venue LOB with toxic-flow burst regimes.

    Returns a dictionary containing:
    - ``steps``: list of ``OrderBookStep`` snapshots
    - ``flow_events``: list of dicts suitable for ``compute_vpin_series``
    - ``toxic_windows``: resolved ``((start, end), ...)`` intervals
    - ``regime_counts``: step counts by regime
    - ``initial_mid`` / ``final_mid`` / ``tick_size``
    """
    seed_i = _validate_int(seed, "seed")
    n = _validate_int(n_steps, "n_steps", min_value=24, max_value=10_000)
    mid0 = _validate_float(initial_mid, "initial_mid", allow_zero=False, allow_negative=False)
    tick = _validate_float(tick_size, "tick_size", allow_zero=False, allow_negative=False)

    if toxic_windows is None:
        resolved_windows = default_toxic_windows(n)
    else:
        parsed: list[tuple[int, int]] = []
        for idx, win in enumerate(toxic_windows):
            if len(win) != 2:
                raise ValueError(f"toxic_windows[{idx}] must be a (start, end) pair.")
            s = _validate_int(win[0], f"toxic_windows[{idx}][0]", min_value=0, max_value=n - 1)
            e = _validate_int(win[1], f"toxic_windows[{idx}][1]", min_value=s + 1, max_value=n)
            parsed.append((s, e))
        resolved_windows = tuple(parsed)

    rng = random.Random(seed_i)
    venue_specs = default_venue_specs()
    lit_levels = venue_specs[VENUE_LIT_PRIMARY].book_levels

    def _classify_regime(t: int) -> tuple[str, int]:
        for idx, (ws, we) in enumerate(resolved_windows):
            if ws <= t < we:
                return REGIME_TOXIC, idx
        for idx, (_, we) in enumerate(resolved_windows):
            if we <= t < min(n, we + 8):
                return REGIME_RECOVERY, idx
        return REGIME_CALM, -1

    mid = mid0
    steps: list[OrderBookStep] = []
    flow_events: list[dict[str, Any]] = []
    regime_counts: dict[str, int] = {
        REGIME_CALM: 0,
        REGIME_TOXIC: 0,
        REGIME_RECOVERY: 0,
    }

    for t in range(n):
        regime, burst_idx = _classify_regime(t)
        regime_counts[regime] += 1

        if regime == REGIME_CALM:
            total_vol = rng.uniform(5_500.0, 8_500.0)
            buy_frac = max(0.32, min(0.68, 0.50 + rng.gauss(0.0, 0.055)))
            half_spread_ticks = 1.0 if rng.random() < 0.72 else 1.5
            top_depth = rng.randint(1_800, 2_700)
            level_step_depth = rng.randint(400, 800)
            dark_liq = rng.randint(1_200, 2_100)
            iex_liq = rng.randint(850, 1_350)
            base_as_bps = rng.uniform(0.35, 0.90)
            mid_drift = rng.gauss(0.0, 0.008)
        elif regime == REGIME_TOXIC:
            total_vol = rng.uniform(12_000.0, 17_500.0)
            # Alternate informed burst direction across windows so tape stays realistic
            # while generating severe order-flow imbalance |V_b - V_s| / V in both bursts.
            if burst_idx % 2 == 0:
                buy_frac = max(0.80, min(0.96, 0.89 + rng.gauss(0.0, 0.03)))
                mid_drift = rng.uniform(0.003, 0.009)
            else:
                buy_frac = max(0.04, min(0.20, 0.11 + rng.gauss(0.0, 0.03)))
                mid_drift = -rng.uniform(0.003, 0.009)
            half_spread_ticks = rng.choice((4.0, 5.0, 6.0, 7.0))
            top_depth = rng.randint(350, 750)
            level_step_depth = rng.randint(250, 550)
            dark_liq = rng.randint(150, 350)
            iex_liq = rng.randint(700, 1_100)
            base_as_bps = rng.uniform(7.5, 12.5)
        else:  # REGIME_RECOVERY
            total_vol = rng.uniform(7_000.0, 10_000.0)
            buy_frac = max(0.34, min(0.66, 0.50 + rng.gauss(0.0, 0.075)))
            half_spread_ticks = rng.choice((2.0, 2.5, 3.0))
            top_depth = rng.randint(1_100, 1_800)
            level_step_depth = rng.randint(350, 700)
            dark_liq = rng.randint(650, 1_200)
            iex_liq = rng.randint(800, 1_250)
            base_as_bps = rng.uniform(1.8, 3.4)
            mid_drift = rng.gauss(0.0, 0.014)

        if t > 0:
            mid = max(1.0, round(mid + mid_drift, 4))

        half_spread = round(half_spread_ticks * tick, 4)
        best_bid = round(mid - half_spread, 4)
        best_ask = round(mid + half_spread, 4)

        bids: list[tuple[float, int]] = []
        asks: list[tuple[float, int]] = []
        for lvl in range(lit_levels):
            bid_px = round(max(tick, best_bid - lvl * tick), 4)
            ask_px = round(best_ask + lvl * tick, 4)
            bid_sz = int(max(100, top_depth + lvl * level_step_depth + rng.randint(-150, 150)))
            ask_sz = int(max(100, top_depth + lvl * level_step_depth + rng.randint(-150, 150)))
            bids.append((bid_px, bid_sz))
            asks.append((ask_px, ask_sz))

        buy_vol = round(total_vol * buy_frac, 4)
        sell_vol = round(total_vol - buy_vol, 4)

        snap = OrderBookStep(
            step=t,
            regime=regime,
            mid_price=mid,
            half_spread=half_spread,
            lit_bids=tuple(bids),
            lit_asks=tuple(asks),
            dark_midpoint_liquidity=dark_liq,
            iex_protected_liquidity=iex_liq,
            market_buy_volume=buy_vol,
            market_sell_volume=sell_vol,
            base_adverse_selection_bps=round(base_as_bps, 4),
        )
        steps.append(snap)
        flow_events.append(
            {
                "step": t,
                "regime": regime,
                "buy_volume": buy_vol,
                "sell_volume": sell_vol,
            }
        )

    return {
        "seed": seed_i,
        "n_steps": n,
        "initial_mid": mid0,
        "final_mid": steps[-1].mid_price,
        "tick_size": tick,
        "toxic_windows": resolved_windows,
        "regime_counts": regime_counts,
        "steps": steps,
        "flow_events": flow_events,
    }


# ---------------------------------------------------------------------------
# 2. VPIN (Volume-Synchronized Probability of Informed Trading) Calculator
# ---------------------------------------------------------------------------


def compute_vpin_series(
    events: Sequence[Mapping[str, Any]],
    *,
    bucket_volume: float = 20_000.0,
    window_buckets: int = 8,
) -> dict[str, Any]:
    """Compute exact volume-synchronized VPIN strictly bounded in ``[0.0, 1.0]``.

    Implements Easley, Lopez de Prado & O'Hara (2012) volume-clock bucketing
    with exact fractional volume splitting across bucket boundaries so total
    market volume is conserved without leakage.

    Each element of ``events`` must contain ``buy_volume`` and ``sell_volume``
    (non-negative finite numbers) and may optionally contain ``step`` (int) and
    ``regime`` (str).
    """
    v_bucket = _validate_float(bucket_volume, "bucket_volume", allow_zero=False, allow_negative=False)
    win = _validate_int(window_buckets, "window_buckets", min_value=1, max_value=500)
    if not events:
        raise ValueError("events must be a non-empty sequence.")

    buckets: list[dict[str, Any]] = []
    bucket_imbalances: list[float] = []
    step_vpin: list[float] = []
    step_regimes: list[str] = []

    cur_buy = 0.0
    cur_sell = 0.0
    cur_vol = 0.0
    latest_vpin = 0.0
    total_input_volume = 0.0

    for idx, ev in enumerate(events):
        if not isinstance(ev, Mapping):
            raise ValueError(f"events[{idx}] must be a mapping.")
        b_vol = _validate_float(ev.get("buy_volume"), f"events[{idx}].buy_volume", allow_negative=False)
        s_vol = _validate_float(ev.get("sell_volume"), f"events[{idx}].sell_volume", allow_negative=False)
        step_id = ev.get("step", idx)
        _validate_int(step_id, f"events[{idx}].step", min_value=0)
        regime = str(ev.get("regime", REGIME_CALM))
        step_regimes.append(regime)

        ev_total = b_vol + s_vol
        total_input_volume += ev_total
        if ev_total <= 0.0:
            step_vpin.append(latest_vpin)
            continue

        buy_ratio = b_vol / ev_total
        sell_ratio = 1.0 - buy_ratio
        remaining = ev_total

        while remaining > 1e-12:
            space = v_bucket - cur_vol
            take = remaining if remaining < space else space
            cur_buy += take * buy_ratio
            cur_sell += take * sell_ratio
            cur_vol += take
            remaining -= take

            if cur_vol >= v_bucket - 1e-9:
                raw_imb = abs(cur_buy - cur_sell) / v_bucket
                imbalance = max(0.0, min(1.0, raw_imb))
                bucket_imbalances.append(imbalance)

                window_slice = bucket_imbalances[-win:]
                vpin_val = sum(window_slice) / len(window_slice)
                vpin_val = max(0.0, min(1.0, vpin_val))
                latest_vpin = vpin_val

                buckets.append(
                    {
                        "bucket_index": len(buckets),
                        "end_step": step_id,
                        "regime": regime,
                        "buy_volume": round(cur_buy, 4),
                        "sell_volume": round(cur_sell, 4),
                        "total_volume": round(cur_vol, 4),
                        "imbalance": round(imbalance, 6),
                        "vpin": round(vpin_val, 6),
                    }
                )
                cur_buy = 0.0
                cur_sell = 0.0
                cur_vol = 0.0

        step_vpin.append(round(latest_vpin, 6))

    bucket_vpins = [b["vpin"] for b in buckets]
    all_values = bucket_vpins + step_vpin
    all_bounded = all(0.0 <= v <= 1.0 and math.isfinite(v) for v in all_values) if all_values else True

    calm_vals = [v for v, r in zip(step_vpin, step_regimes) if r == REGIME_CALM]
    toxic_vals = [v for v, r in zip(step_vpin, step_regimes) if r == REGIME_TOXIC]
    recovery_vals = [v for v, r in zip(step_vpin, step_regimes) if r == REGIME_RECOVERY]

    max_vpin_calm = max(calm_vals) if calm_vals else 0.0
    mean_vpin_calm = (sum(calm_vals) / len(calm_vals)) if calm_vals else 0.0
    max_vpin_toxic = max(toxic_vals) if toxic_vals else 0.0
    mean_vpin_toxic = (sum(toxic_vals) / len(toxic_vals)) if toxic_vals else 0.0
    mean_vpin_recovery = (sum(recovery_vals) / len(recovery_vals)) if recovery_vals else 0.0

    toxicity_spike_detected = bool(toxic_vals and calm_vals and (max_vpin_toxic > max_vpin_calm))

    return {
        "bucket_volume": v_bucket,
        "window_buckets": win,
        "total_input_volume": round(total_input_volume, 4),
        "bucket_count": len(buckets),
        "residual_bucket_volume": round(cur_vol, 4),
        "buckets": buckets,
        "step_vpin": step_vpin,
        "summary": {
            "bucket_count": len(buckets),
            "min_vpin": round(min(all_values), 6) if all_values else 0.0,
            "max_vpin": round(max(all_values), 6) if all_values else 0.0,
            "mean_vpin": round(sum(step_vpin) / len(step_vpin), 6) if step_vpin else 0.0,
            "max_vpin_calm": round(max_vpin_calm, 6),
            "mean_vpin_calm": round(mean_vpin_calm, 6),
            "max_vpin_toxic": round(max_vpin_toxic, 6),
            "mean_vpin_toxic": round(mean_vpin_toxic, 6),
            "mean_vpin_recovery": round(mean_vpin_recovery, 6),
            "all_bounded_unit_interval": all_bounded,
            "toxicity_spike_detected": toxicity_spike_detected,
        },
    }


# ---------------------------------------------------------------------------
# 3. Order-Book Execution & Smart Order Router (SOR) Engine
# ---------------------------------------------------------------------------


def walk_lit_orderbook(
    levels: Sequence[tuple[float, int]],
    shares: int,
    *,
    side: str,
    tick_size: float = 0.01,
    overflow_tranche: int = 2_000,
) -> tuple[int, float, int]:
    """Walk a multi-level lit limit-order book for ``shares`` and return ``(filled, vwap, levels_hit)``.

    If ``shares`` exceeds total displayed book depth, additional liquidity is
    sourced at progressively worse synthetic ticks (1 tick per ``overflow_tranche``
    shares) so large naive sweeps incur realistic book-walk slippage.
    """
    qty = _validate_int(shares, "shares", min_value=0)
    side_norm = _validate_side(side)
    tick = _validate_float(tick_size, "tick_size", allow_zero=False, allow_negative=False)
    tranche = _validate_int(overflow_tranche, "overflow_tranche", min_value=1)
    if qty == 0:
        return 0, 0.0, 0
    if not levels:
        raise ValueError("levels must be non-empty when shares > 0.")

    remaining = qty
    notional = 0.0
    levels_hit = 0
    last_px = levels[0][0]

    for px, sz in levels:
        if remaining <= 0:
            break
        take = remaining if remaining < sz else sz
        notional += take * px
        remaining -= take
        levels_hit += 1
        last_px = px

    # Synthetic depth beyond visible levels when sweeping deeply
    sign = 1.0 if side_norm == "BUY" else -1.0
    overflow_step = 1
    while remaining > 0:
        take = remaining if remaining < tranche else tranche
        px = max(tick, last_px + sign * overflow_step * tick)
        notional += take * px
        remaining -= take
        levels_hit += 1
        overflow_step += 1

    return qty, notional / qty, levels_hit


def _shift_levels(
    levels: Sequence[tuple[float, int]],
    delta: float,
    tick_size: float,
) -> tuple[tuple[float, int], ...]:
    if abs(delta) < 1e-12:
        return tuple(levels)
    return tuple((round(max(tick_size, px + delta), 4), sz) for px, sz in levels)


def _execute_strategy(
    *,
    strategy_name: str,
    steps: Sequence[OrderBookStep],
    step_vpin: Sequence[float],
    target_shares: int,
    side: str,
    tick_size: float,
    venue_specs: Mapping[str, VenueSpec],
    vpin_elevated_threshold: float,
    vpin_toxic_threshold: float,
) -> dict[str, Any]:
    """Execute ``target_shares`` using the specified strategy on a deterministic tape."""
    n_steps = len(steps)
    side_norm = _validate_side(side)
    sign = 1.0 if side_norm == "BUY" else -1.0
    arrival_price = steps[0].mid_price

    venue_fills: dict[str, int] = {v: 0 for v in VENUES}
    venue_notional: dict[str, float] = {v: 0.0 for v in VENUES}
    venue_effective_notional: dict[str, float] = {v: 0.0 for v in VENUES}

    # Cost attribution accumulators (share-weighted bps)
    spread_walk_bps_sum = 0.0
    fee_bps_sum = 0.0
    adverse_selection_bps_sum = 0.0
    permanent_impact_bps_sum = 0.0
    timing_drift_bps_sum = 0.0

    cumulative_perm_impact_bps = 0.0
    remaining = target_shares
    total_notional = 0.0
    total_effective_notional = 0.0
    child_order_count = 0

    lit_shares_calm = 0
    lit_shares_toxic = 0
    total_shares_calm = 0
    total_shares_toxic = 0
    vpin_regime_steps = {"calm": 0, "elevated": 0, "toxic": 0}

    def _record_fill(
        *,
        venue_id: str,
        qty: int,
        raw_exec_price: float,
        fee_bps: float,
        adverse_bps: float,
        mid_eff: float,
        mid_exog: float,
        regime: str,
    ) -> None:
        nonlocal remaining, total_notional, total_effective_notional, child_order_count
        nonlocal spread_walk_bps_sum, fee_bps_sum, adverse_selection_bps_sum
        nonlocal permanent_impact_bps_sum, timing_drift_bps_sum
        nonlocal cumulative_perm_impact_bps
        nonlocal lit_shares_calm, lit_shares_toxic, total_shares_calm, total_shares_toxic

        if qty <= 0:
            return
        spec = venue_specs[venue_id]

        # Effective price incorporates adverse selection realization + venue fee/rebate
        adverse_mult = 1.0 + sign * (adverse_bps / 10_000.0)
        exec_price_with_as = raw_exec_price * adverse_mult
        fee_mult = 1.0 + sign * (fee_bps / 10_000.0)
        effective_price = exec_price_with_as * fee_mult

        # Decompose cost vs arrival_price in bps
        spread_walk_bps = sign * ((raw_exec_price - mid_eff) / arrival_price) * 10_000.0
        perm_bps = sign * ((mid_eff - mid_exog) / arrival_price) * 10_000.0
        drift_bps = sign * ((mid_exog - arrival_price) / arrival_price) * 10_000.0

        spread_walk_bps_sum += qty * spread_walk_bps
        permanent_impact_bps_sum += qty * perm_bps
        timing_drift_bps_sum += qty * drift_bps
        adverse_selection_bps_sum += qty * adverse_bps
        fee_bps_sum += qty * fee_bps

        venue_fills[venue_id] += qty
        venue_notional[venue_id] += qty * raw_exec_price
        venue_effective_notional[venue_id] += qty * effective_price
        total_notional += qty * raw_exec_price
        total_effective_notional += qty * effective_price
        remaining -= qty
        child_order_count += 1

        if regime == REGIME_CALM:
            total_shares_calm += qty
            if venue_id == VENUE_LIT_PRIMARY:
                lit_shares_calm += qty
        elif regime == REGIME_TOXIC:
            total_shares_toxic += qty
            if venue_id == VENUE_LIT_PRIMARY:
                lit_shares_toxic += qty

        # Update endogenous permanent market impact from this child fill
        toxic_amp = 1.45 if regime == REGIME_TOXIC else 1.0
        cumulative_perm_impact_bps += (qty / 10_000.0) * spec.permanent_impact_bps_per_10k * toxic_amp

    # Static TWAP base schedule
    twap_base = target_shares // n_steps
    twap_rem = target_shares % n_steps

    lit_spec = venue_specs[VENUE_LIT_PRIMARY]
    dark_spec = venue_specs[VENUE_MIDPOINT_DARK]
    iex_spec = venue_specs[VENUE_IEX_SPEEDBUMP]

    for t, snap in enumerate(steps):
        if remaining <= 0:
            break

        # Strictly causal VPIN from step t - 1 (zero look-ahead)
        causal_vpin = step_vpin[t - 1] if t > 0 else 0.0
        if causal_vpin < vpin_elevated_threshold:
            vpin_regime_steps["calm"] += 1
        elif causal_vpin < vpin_toxic_threshold:
            vpin_regime_steps["elevated"] += 1
        else:
            vpin_regime_steps["toxic"] += 1

        mid_exog = snap.mid_price
        mid_eff = mid_exog * (1.0 + sign * (cumulative_perm_impact_bps / 10_000.0))
        shift = mid_eff - mid_exog

        book_levels = _shift_levels(
            snap.lit_asks if side_norm == "BUY" else snap.lit_bids,
            shift,
            tick_size,
        )

        if strategy_name == "naive_market_sweep":
            # Full-size aggressive sweep on LIT_PRIMARY at t=0
            qty = remaining
            _, vwap_px, _ = walk_lit_orderbook(
                book_levels, qty, side=side_norm, tick_size=tick_size
            )
            # Almgren-Chriss intra-slice impact: sweeping a large block in a single bar
            # realizes half of its own permanent impact during execution.
            intra_slice_perm_bps = 0.5 * (qty / 10_000.0) * lit_spec.permanent_impact_bps_per_10k
            vwap_with_impact = vwap_px * (1.0 + sign * (intra_slice_perm_bps / 10_000.0))
            as_bps = snap.base_adverse_selection_bps * lit_spec.adverse_selection_multiplier + 1.5
            _record_fill(
                venue_id=VENUE_LIT_PRIMARY,
                qty=qty,
                raw_exec_price=vwap_with_impact,
                fee_bps=lit_spec.taker_fee_bps,
                adverse_bps=as_bps,
                mid_eff=mid_eff,
                mid_exog=mid_exog,
                regime=snap.regime,
            )
            break

        if strategy_name == "static_twap":
            qty = min(remaining, twap_base + (1 if t < twap_rem else 0))
            if t == n_steps - 1:
                qty = remaining
            _, vwap_px, _ = walk_lit_orderbook(
                book_levels, qty, side=side_norm, tick_size=tick_size
            )
            as_bps = snap.base_adverse_selection_bps * lit_spec.adverse_selection_multiplier
            _record_fill(
                venue_id=VENUE_LIT_PRIMARY,
                qty=qty,
                raw_exec_price=vwap_px,
                fee_bps=lit_spec.taker_fee_bps,
                adverse_bps=as_bps,
                mid_eff=mid_eff,
                mid_exog=mid_exog,
                regime=snap.regime,
            )
            continue

        if strategy_name == "vpin_adaptive_sor":
            rem_steps = n_steps - t
            if rem_steps <= 1:
                # Final step cleanup: exhaust dark -> IEX -> lit to guarantee exact conservation
                slice_target = remaining
                dark_qty = min(slice_target, snap.dark_midpoint_liquidity)
                if dark_qty > 0:
                    _record_fill(
                        venue_id=VENUE_MIDPOINT_DARK,
                        qty=dark_qty,
                        raw_exec_price=mid_eff,
                        fee_bps=dark_spec.taker_fee_bps,
                        adverse_bps=snap.base_adverse_selection_bps * dark_spec.adverse_selection_multiplier,
                        mid_eff=mid_eff,
                        mid_exog=mid_exog,
                        regime=snap.regime,
                    )
                iex_qty = min(remaining, snap.iex_protected_liquidity)
                if iex_qty > 0:
                    iex_px = mid_eff + sign * (0.25 * tick_size)
                    _record_fill(
                        venue_id=VENUE_IEX_SPEEDBUMP,
                        qty=iex_qty,
                        raw_exec_price=iex_px,
                        fee_bps=iex_spec.taker_fee_bps,
                        adverse_bps=snap.base_adverse_selection_bps * iex_spec.adverse_selection_multiplier,
                        mid_eff=mid_eff,
                        mid_exog=mid_exog,
                        regime=snap.regime,
                    )
                if remaining > 0:
                    lit_qty = remaining
                    _, vwap_px, _ = walk_lit_orderbook(
                        book_levels, lit_qty, side=side_norm, tick_size=tick_size
                    )
                    _record_fill(
                        venue_id=VENUE_LIT_PRIMARY,
                        qty=lit_qty,
                        raw_exec_price=vwap_px,
                        fee_bps=lit_spec.taker_fee_bps,
                        adverse_bps=snap.base_adverse_selection_bps * lit_spec.adverse_selection_multiplier,
                        mid_eff=mid_eff,
                        mid_exog=mid_exog,
                        regime=snap.regime,
                    )
                continue

            base_rate = remaining / rem_steps

            if causal_vpin < vpin_elevated_threshold:
                # CALM FLOW: Opportunistically harvest midpoint dark + IEX pegged + passive lit
                slice_target = min(remaining, max(1, int(round(base_rate * 1.35))))
                dark_qty = min(slice_target, snap.dark_midpoint_liquidity)
                if dark_qty > 0:
                    _record_fill(
                        venue_id=VENUE_MIDPOINT_DARK,
                        qty=dark_qty,
                        raw_exec_price=mid_eff,
                        fee_bps=dark_spec.taker_fee_bps,
                        adverse_bps=snap.base_adverse_selection_bps * dark_spec.adverse_selection_multiplier,
                        mid_eff=mid_eff,
                        mid_exog=mid_exog,
                        regime=snap.regime,
                    )
                rem_slice = min(remaining, slice_target - dark_qty)
                if rem_slice > 0:
                    iex_qty = min(rem_slice, int(round(rem_slice * 0.65)), snap.iex_protected_liquidity)
                    if iex_qty > 0:
                        iex_px = mid_eff + sign * (0.20 * tick_size)
                        _record_fill(
                            venue_id=VENUE_IEX_SPEEDBUMP,
                            qty=iex_qty,
                            raw_exec_price=iex_px,
                            fee_bps=iex_spec.taker_fee_bps,
                            adverse_bps=snap.base_adverse_selection_bps * iex_spec.adverse_selection_multiplier,
                            mid_eff=mid_eff,
                            mid_exog=mid_exog,
                            regime=snap.regime,
                        )
                    rem_slice -= iex_qty
                if rem_slice > 0:
                    # Passive top-of-book posting on LIT_PRIMARY in calm flow earns maker rebate
                    passive_px = mid_eff - sign * (0.25 * snap.half_spread)
                    passive_as = snap.base_adverse_selection_bps * 0.65
                    _record_fill(
                        venue_id=VENUE_LIT_PRIMARY,
                        qty=min(remaining, rem_slice),
                        raw_exec_price=passive_px,
                        fee_bps=lit_spec.maker_rebate_bps,
                        adverse_bps=passive_as,
                        mid_eff=mid_eff,
                        mid_exog=mid_exog,
                        regime=snap.regime,
                    )

            elif causal_vpin < vpin_toxic_threshold:
                # ELEVATED TOXICITY: Throttle pace, favor IEX speedbump & selective dark
                slice_target = min(remaining, max(1, int(round(base_rate * 0.65))))
                dark_cap = int(round(snap.dark_midpoint_liquidity * 0.55))
                dark_qty = min(slice_target, dark_cap)
                if dark_qty > 0:
                    _record_fill(
                        venue_id=VENUE_MIDPOINT_DARK,
                        qty=dark_qty,
                        raw_exec_price=mid_eff,
                        fee_bps=dark_spec.taker_fee_bps,
                        adverse_bps=snap.base_adverse_selection_bps * dark_spec.adverse_selection_multiplier,
                        mid_eff=mid_eff,
                        mid_exog=mid_exog,
                        regime=snap.regime,
                    )
                rem_slice = min(remaining, slice_target - dark_qty)
                if rem_slice > 0:
                    iex_qty = min(rem_slice, snap.iex_protected_liquidity)
                    if iex_qty > 0:
                        iex_px = mid_eff + sign * (0.30 * tick_size)
                        _record_fill(
                            venue_id=VENUE_IEX_SPEEDBUMP,
                            qty=iex_qty,
                            raw_exec_price=iex_px,
                            fee_bps=iex_spec.taker_fee_bps,
                            adverse_bps=snap.base_adverse_selection_bps * iex_spec.adverse_selection_multiplier,
                            mid_eff=mid_eff,
                            mid_exog=mid_exog,
                            regime=snap.regime,
                        )
                    rem_slice -= iex_qty
                if rem_slice > 0:
                    # Small defensive lit fill only if needed
                    lit_qty = min(remaining, rem_slice)
                    _, vwap_px, _ = walk_lit_orderbook(
                        book_levels, lit_qty, side=side_norm, tick_size=tick_size
                    )
                    _record_fill(
                        venue_id=VENUE_LIT_PRIMARY,
                        qty=lit_qty,
                        raw_exec_price=vwap_px,
                        fee_bps=lit_spec.taker_fee_bps,
                        adverse_bps=snap.base_adverse_selection_bps * lit_spec.adverse_selection_multiplier,
                        mid_eff=mid_eff,
                        mid_exog=mid_exog,
                        regime=snap.regime,
                    )

            else:
                # TOXIC SPIKE: Strongly throttle participation & route defensively to IEX speedbump
                # Avoid crossing wide lit spreads or resting unshielded on LIT_PRIMARY.
                slice_target = min(remaining, max(1, int(round(base_rate * 0.25))))
                iex_qty = min(slice_target, snap.iex_protected_liquidity)
                if iex_qty > 0:
                    iex_px = mid_eff + sign * (0.35 * tick_size)
                    _record_fill(
                        venue_id=VENUE_IEX_SPEEDBUMP,
                        qty=iex_qty,
                        raw_exec_price=iex_px,
                        fee_bps=iex_spec.taker_fee_bps,
                        adverse_bps=snap.base_adverse_selection_bps * iex_spec.adverse_selection_multiplier,
                        mid_eff=mid_eff,
                        mid_exog=mid_exog,
                        regime=snap.regime,
                    )
                # Only touch LIT_PRIMARY during toxic spikes if runway urgency forces it
                rem_slice = min(remaining, slice_target - iex_qty)
                if rem_slice > 0 and rem_steps <= 10:
                    _, vwap_px, _ = walk_lit_orderbook(
                        book_levels, rem_slice, side=side_norm, tick_size=tick_size
                    )
                    _record_fill(
                        venue_id=VENUE_LIT_PRIMARY,
                        qty=rem_slice,
                        raw_exec_price=vwap_px,
                        fee_bps=lit_spec.taker_fee_bps,
                        adverse_bps=snap.base_adverse_selection_bps * lit_spec.adverse_selection_multiplier,
                        mid_eff=mid_eff,
                        mid_exog=mid_exog,
                        regime=snap.regime,
                    )
            continue

        raise ValueError(f"Unknown strategy_name: {strategy_name!r}")

    total_filled = sum(venue_fills.values())
    vwap = total_notional / total_filled if total_filled > 0 else 0.0
    effective_vwap = total_effective_notional / total_filled if total_filled > 0 else 0.0
    is_bps = sign * ((effective_vwap - arrival_price) / arrival_price) * 10_000.0 if total_filled > 0 else 0.0

    venue_fill_pct = {
        v: round((venue_fills[v] / total_filled) * 100.0, 4) if total_filled > 0 else 0.0
        for v in VENUES
    }
    dark_and_iex_pct = round(
        venue_fill_pct[VENUE_MIDPOINT_DARK] + venue_fill_pct[VENUE_IEX_SPEEDBUMP], 4
    )

    return {
        "strategy": strategy_name,
        "side": side_norm,
        "target_shares": target_shares,
        "total_filled_shares": total_filled,
        "share_conservation_exact": total_filled == target_shares,
        "child_order_count": child_order_count,
        "arrival_price": round(arrival_price, 6),
        "vwap": round(vwap, 6),
        "effective_vwap": round(effective_vwap, 6),
        "implementation_shortfall_bps": round(is_bps, 6),
        "venue_fills": venue_fills,
        "venue_fill_pct": venue_fill_pct,
        "dark_and_iex_fill_pct": dark_and_iex_pct,
        "cost_breakdown_bps": {
            "spread_and_book_walk_bps": round(spread_walk_bps_sum / total_filled, 6) if total_filled else 0.0,
            "permanent_impact_bps": round(permanent_impact_bps_sum / total_filled, 6) if total_filled else 0.0,
            "adverse_selection_bps": round(adverse_selection_bps_sum / total_filled, 6) if total_filled else 0.0,
            "fees_and_rebates_bps": round(fee_bps_sum / total_filled, 6) if total_filled else 0.0,
            "timing_drift_bps": round(timing_drift_bps_sum / total_filled, 6) if total_filled else 0.0,
        },
        "regime_participation": {
            "lit_shares_calm": lit_shares_calm,
            "lit_shares_toxic": lit_shares_toxic,
            "total_shares_calm": total_shares_calm,
            "total_shares_toxic": total_shares_toxic,
            "vpin_regime_steps": vpin_regime_steps,
        },
    }


def run_sor_execution_comparison(
    *,
    seed: int = 2026,
    n_steps: int = 240,
    target_shares: int = 100_000,
    side: str = "BUY",
    initial_mid: float = 100.0,
    tick_size: float = 0.01,
    bucket_volume: float = 20_000.0,
    window_buckets: int = 8,
    vpin_elevated_threshold: float = 0.40,
    vpin_toxic_threshold: float = 0.62,
    toxic_windows: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Run full multi-venue LOB + VPIN + SOR comparison and return canonical manifest dict."""
    seed_i = _validate_int(seed, "seed")
    steps_i = _validate_int(n_steps, "n_steps", min_value=24, max_value=10_000)
    shares_i = _validate_int(target_shares, "target_shares", min_value=100, max_value=100_000_000)
    side_norm = _validate_side(side)
    mid0 = _validate_float(initial_mid, "initial_mid", allow_zero=False, allow_negative=False)
    tick = _validate_float(tick_size, "tick_size", allow_zero=False, allow_negative=False)
    v_bucket = _validate_float(bucket_volume, "bucket_volume", allow_zero=False, allow_negative=False)
    win = _validate_int(window_buckets, "window_buckets", min_value=1, max_value=500)
    elev_thr = _validate_float(vpin_elevated_threshold, "vpin_elevated_threshold", allow_negative=False)
    tox_thr = _validate_float(vpin_toxic_threshold, "vpin_toxic_threshold", allow_negative=False)
    if not (0.0 < elev_thr < tox_thr < 1.0):
        raise ValueError(
            "Thresholds must satisfy 0.0 < vpin_elevated_threshold < vpin_toxic_threshold < 1.0."
        )

    sim = simulate_multi_venue_orderbook(
        seed=seed_i,
        n_steps=steps_i,
        initial_mid=mid0,
        tick_size=tick,
        toxic_windows=toxic_windows,
    )
    vpin_res = compute_vpin_series(
        sim["flow_events"],
        bucket_volume=v_bucket,
        window_buckets=win,
    )
    venue_specs = default_venue_specs()

    strategy_names = ("naive_market_sweep", "static_twap", "vpin_adaptive_sor")
    strategies: dict[str, dict[str, Any]] = {}
    for sname in strategy_names:
        strategies[sname] = _execute_strategy(
            strategy_name=sname,
            steps=sim["steps"],
            step_vpin=vpin_res["step_vpin"],
            target_shares=shares_i,
            side=side_norm,
            tick_size=tick,
            venue_specs=venue_specs,
            vpin_elevated_threshold=elev_thr,
            vpin_toxic_threshold=tox_thr,
        )

    naive_is = strategies["naive_market_sweep"]["implementation_shortfall_bps"]
    twap_is = strategies["static_twap"]["implementation_shortfall_bps"]
    sor_is = strategies["vpin_adaptive_sor"]["implementation_shortfall_bps"]

    savings_vs_naive_bps = round(naive_is - sor_is, 6)
    savings_vs_twap_bps = round(twap_is - sor_is, 6)
    notional_order = shares_i * mid0
    notional_savings_vs_naive_usd = round((savings_vs_naive_bps / 10_000.0) * notional_order, 2)
    notional_savings_vs_twap_usd = round((savings_vs_twap_bps / 10_000.0) * notional_order, 2)

    vpin_summary = vpin_res["summary"]
    vpin_bounded_ok = bool(vpin_summary["all_bounded_unit_interval"])
    vpin_toxic_ok = bool(vpin_summary["toxicity_spike_detected"])
    conservation_ok = all(
        sum(strategies[s]["venue_fills"].values()) == shares_i
        and strategies[s]["share_conservation_exact"]
        for s in strategy_names
    )
    sor_beats_naive_ok = bool(sor_is < naive_is)
    sor_beats_twap_ok = bool(sor_is < twap_is)

    sor_reg = strategies["vpin_adaptive_sor"]["regime_participation"]
    twap_reg = strategies["static_twap"]["regime_participation"]
    sor_throttles_lit_toxic_ok = bool(
        sor_reg["lit_shares_toxic"] < twap_reg["lit_shares_toxic"]
    )

    all_gates_passed = bool(
        vpin_bounded_ok
        and vpin_toxic_ok
        and conservation_ok
        and sor_beats_naive_ok
        and sor_beats_twap_ok
        and sor_throttles_lit_toxic_ok
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "source_repo": SOURCE_REPO,
        "target_entrypoint": TARGET_ENTRYPOINT,
        "config": {
            "seed": seed_i,
            "n_steps": steps_i,
            "target_shares": shares_i,
            "side": side_norm,
            "initial_mid": mid0,
            "final_mid": sim["final_mid"],
            "tick_size": tick,
            "bucket_volume": v_bucket,
            "window_buckets": win,
            "vpin_elevated_threshold": elev_thr,
            "vpin_toxic_threshold": tox_thr,
            "toxic_windows": [list(w) for w in sim["toxic_windows"]],
            "regime_counts": sim["regime_counts"],
        },
        "venues": {vid: venue_specs[vid].to_dict() for vid in VENUES},
        "vpin_summary": vpin_summary,
        "strategies": strategies,
        "comparison": {
            "naive_is_bps": naive_is,
            "twap_is_bps": twap_is,
            "sor_is_bps": sor_is,
            "is_savings_vs_naive_bps": savings_vs_naive_bps,
            "is_savings_vs_twap_bps": savings_vs_twap_bps,
            "notional_order_usd": round(notional_order, 2),
            "notional_savings_vs_naive_usd": notional_savings_vs_naive_usd,
            "notional_savings_vs_twap_usd": notional_savings_vs_twap_usd,
        },
        "routing_policy": {
            "vpin_elevated_threshold": elev_thr,
            "vpin_toxic_threshold": tox_thr,
            "calm_flow_priority": [VENUE_MIDPOINT_DARK, VENUE_IEX_SPEEDBUMP, VENUE_LIT_PRIMARY],
            "elevated_flow_priority": [VENUE_IEX_SPEEDBUMP, VENUE_MIDPOINT_DARK, VENUE_LIT_PRIMARY],
            "toxic_flow_priority": [VENUE_IEX_SPEEDBUMP],
            "pacing_multipliers": {
                "calm": 1.35,
                "elevated": 0.65,
                "toxic": 0.25,
            },
        },
        "gate_summary": {
            "vpin_bounded_0_1_passed": vpin_bounded_ok,
            "vpin_detects_toxic_burst_passed": vpin_toxic_ok,
            "share_conservation_passed": conservation_ok,
            "sor_beats_naive_is_passed": sor_beats_naive_ok,
            "sor_beats_twap_is_passed": sor_beats_twap_ok,
            "sor_throttles_lit_in_toxic_passed": sor_throttles_lit_toxic_ok,
            "all_gates_passed": all_gates_passed,
        },
    }


def export_sor_microstructure_manifest(
    *,
    seed: int = 2026,
    n_steps: int = 240,
    target_shares: int = 100_000,
    side: str = "BUY",
    bucket_volume: float = 20_000.0,
    window_buckets: int = 8,
) -> dict[str, Any]:
    """Zero-argument-ready canonical ``sor_microstructure_manifest.v1`` export for ``investments``."""
    return run_sor_execution_comparison(
        seed=seed,
        n_steps=n_steps,
        target_shares=target_shares,
        side=side,
        bucket_volume=bucket_volume,
        window_buckets=window_buckets,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Order-Book Microstructure, VPIN Toxicity & Smart-Order-Router Lab "
            "and emit canonical sor_microstructure_manifest.v1 JSON."
        )
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic PRNG seed.")
    parser.add_argument("--steps", type=int, default=240, help="Number of simulated order-book steps.")
    parser.add_argument("--target-shares", type=int, default=100_000, help="Parent order share size.")
    parser.add_argument("--side", type=str, default="BUY", choices=["BUY", "SELL"], help="Order side.")
    parser.add_argument("--bucket-volume", type=float, default=20_000.0, help="VPIN volume bucket size.")
    parser.add_argument("--window-buckets", type=int, default=8, help="Rolling VPIN bucket window.")
    parser.add_argument("--output", type=str, default=None, help="Optional file path to write JSON manifest.")
    parser.add_argument("--compact", action="store_true", help="Emit compact single-line JSON.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = export_sor_microstructure_manifest(
        seed=args.seed,
        n_steps=args.steps,
        target_shares=args.target_shares,
        side=args.side,
        bucket_volume=args.bucket_volume,
        window_buckets=args.window_buckets,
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
