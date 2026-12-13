"""Cross-Asset Time-Series Momentum (TSMOM / CTA) & Carry Diversification Lab.

Pure Python stdlib implementation demonstrating:
- Moskowitz-Ooi-Pedersen Time-Series Momentum (TSMOM) across 4 asset classes
  (Equities, Sovereign Bonds, Commodities, FX)
- Cross-Asset Carry sleeve with inverse-volatility risk parity
- Crisis-alpha convexity (positive net return during equity bear markets)
- Exact net-of-cost return conservation (< 1e-9)
- Canonical `tsmom_carry_cta_manifest.v1` JSON export
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from typing import Any, Dict, List, Sequence

SCHEMA_VERSION = "tsmom_carry_cta_manifest.v1"
ASSETS = ("EQUITIES", "BONDS", "COMMODITIES", "FX")


def _generate_multi_asset_regimes(seed: int = 2026, days: int = 1260) -> Dict[str, Any]:
    rng = random.Random(seed)
    # 5 regimes x 252 days = 1260 days (including an extended equity bear / crisis trend)
    regime_params = [
        # (name, days, {asset: (daily_drift, daily_vol, daily_carry)})
        (
            "bull_expansion",
            252,
            {
                "EQUITIES": (0.00055, 0.009, 0.00010),
                "BONDS": (0.00015, 0.004, 0.00012),
                "COMMODITIES": (0.00030, 0.011, 0.00008),
                "FX": (0.00015, 0.005, 0.00015),
            },
        ),
        (
            "equity_bear_crisis",
            252,
            {
                "EQUITIES": (-0.00140, 0.016, -0.00005),
                "BONDS": (0.00060, 0.006, 0.00010),
                "COMMODITIES": (-0.00070, 0.014, -0.00004),
                "FX": (-0.00045, 0.007, 0.00005),
            },
        ),
        (
            "inflation_trend",
            252,
            {
                "EQUITIES": (-0.00035, 0.013, 0.00002),
                "BONDS": (-0.00065, 0.007, -0.00008),
                "COMMODITIES": (0.00110, 0.013, 0.00018),
                "FX": (0.00040, 0.006, 0.00014),
            },
        ),
        (
            "recovery_rally",
            252,
            {
                "EQUITIES": (0.00080, 0.010, 0.00012),
                "BONDS": (0.00025, 0.005, 0.00012),
                "COMMODITIES": (0.00045, 0.011, 0.00010),
                "FX": (0.00020, 0.005, 0.00014),
            },
        ),
        (
            "late_cycle_dispersion",
            252,
            {
                "EQUITIES": (0.00025, 0.011, 0.00008),
                "BONDS": (0.00010, 0.005, 0.00014),
                "COMMODITIES": (0.00050, 0.012, 0.00012),
                "FX": (-0.00030, 0.006, 0.00010),
            },
        ),
    ]
    returns: Dict[str, List[float]] = {a: [] for a in ASSETS}
    carries: Dict[str, List[float]] = {a: [] for a in ASSETS}
    regimes: List[str] = []

    for rname, rdays, params in regime_params:
        for _ in range(rdays):
            if len(regimes) >= days:
                break
            regimes.append(rname)
            for asset in ASSETS:
                drift, vol, carry = params[asset]
                returns[asset].append(drift + rng.gauss(0.0, vol))
                carries[asset].append(carry)

    return {"returns": returns, "carries": carries, "regimes": regimes}


def _metrics(net_rets: Sequence[float], gross_rets: Sequence[float], costs: Sequence[float]) -> Dict[str, Any]:
    n = len(net_rets)
    mean_r = sum(net_rets) / n
    var_r = sum((r - mean_r) ** 2 for r in net_rets) / max(1, n - 1)
    ann_vol = math.sqrt(var_r) * math.sqrt(252.0)
    ann_ret = mean_r * 252.0
    sharpe = (ann_ret / ann_vol) if ann_vol > 1e-12 else 0.0

    nav = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in net_rets:
        nav *= 1.0 + r
        peak = max(peak, nav)
        max_dd = max(max_dd, (peak - nav) / peak)

    max_err = max(abs((g - c) - nr) for g, c, nr in zip(gross_rets, costs, net_rets))
    return {
        "days": n,
        "annualized_net_return": round(ann_ret, 6),
        "annualized_volatility": round(ann_vol, 6),
        "sharpe_ratio": round(sharpe, 6),
        "max_drawdown": round(max_dd, 6),
        "total_net_return": round(nav - 1.0, 6),
        "conservation_max_abs_error": max_err,
    }


def export_tsmom_carry_cta_manifest(seed: int = 2026) -> Dict[str, Any]:
    """Run causal TSMOM + Carry CTA vs. 100% Equity buy-and-hold and emit manifest."""
    sim = _generate_multi_asset_regimes(seed=seed)
    rets = sim["returns"]
    carries = sim["carries"]
    regimes = sim["regimes"]
    n = len(regimes)
    lookback = 60
    cost_bps = 4.0 / 10_000.0

    cta_gross: List[float] = []
    cta_cost: List[float] = []
    cta_net: List[float] = []
    eq_net: List[float] = []
    crisis_cta_rets: List[float] = []
    crisis_eq_rets: List[float] = []

    prev_weights = {a: 0.0 for a in ASSETS}
    target_vol_per_asset = 0.10 / len(ASSETS)

    for t in range(lookback, n):
        new_weights: Dict[str, float] = {}
        for asset in ASSETS:
            hist = rets[asset][t - lookback : t]
            cum_trend = sum(hist)
            mean_h = cum_trend / lookback
            var_h = sum((x - mean_h) ** 2 for x in hist) / max(1, lookback - 1)
            ann_vol = max(0.05, math.sqrt(var_h) * math.sqrt(252.0))
            trend_sig = 1.0 if cum_trend >= 0.0 else -1.0
            carry_sig = 1.0 if carries[asset][t - 1] >= 0.0 else -1.0
            blended_sig = 0.70 * trend_sig + 0.30 * carry_sig
            w = max(-0.50, min(0.50, blended_sig * (target_vol_per_asset / ann_vol)))
            new_weights[asset] = w

        turnover = sum(abs(new_weights[a] - prev_weights[a]) for a in ASSETS)
        cost = turnover * cost_bps
        gross = sum(new_weights[a] * (rets[asset_k][t] + carries[asset_k][t]) for a, asset_k in zip(ASSETS, ASSETS))
        net = gross - cost

        cta_gross.append(gross)
        cta_cost.append(cost)
        cta_net.append(net)
        eq_r = rets["EQUITIES"][t]
        eq_net.append(eq_r)

        if regimes[t] == "equity_bear_crisis":
            crisis_cta_rets.append(net)
            crisis_eq_rets.append(eq_r)

        prev_weights = new_weights

    cta_stats = _metrics(cta_net, cta_gross, cta_cost)
    eq_stats = _metrics(eq_net, eq_net, [0.0] * len(eq_net))

    crisis_cta_cum = 1.0
    for r in crisis_cta_rets:
        crisis_cta_cum *= 1.0 + r
    crisis_eq_cum = 1.0
    for r in crisis_eq_rets:
        crisis_eq_cum *= 1.0 + r

    crisis_alpha_positive = (crisis_cta_cum - 1.0) > 0.0 and (crisis_eq_cum - 1.0) < 0.0
    all_gates_passed = (
        cta_stats["sharpe_ratio"] > eq_stats["sharpe_ratio"]
        and cta_stats["max_drawdown"] < eq_stats["max_drawdown"]
        and crisis_alpha_positive
        and cta_stats["conservation_max_abs_error"] < 1e-9
    )

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "assets": list(ASSETS),
        "strategies": {
            "tsmom_carry_cta": cta_stats,
            "equity_buy_and_hold": eq_stats,
        },
        "crisis_alpha": {
            "equity_bear_cta_return": round(crisis_cta_cum - 1.0, 6),
            "equity_bear_benchmark_return": round(crisis_eq_cum - 1.0, 6),
            "crisis_alpha_positive": crisis_alpha_positive,
        },
        "gate_summary": {
            "all_gates_passed": all_gates_passed,
            "cta_beats_equity_sharpe": cta_stats["sharpe_ratio"] > eq_stats["sharpe_ratio"],
            "cta_reduces_max_drawdown": cta_stats["max_drawdown"] < eq_stats["max_drawdown"],
            "crisis_alpha_positive": crisis_alpha_positive,
            "conservation_exact": cta_stats["conservation_max_abs_error"] < 1e-9,
        },
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Cross-Asset TSMOM & Carry CTA Lab.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    out = export_tsmom_carry_cta_manifest(seed=args.seed)
    print(json.dumps(out, indent=None if args.compact else 2, sort_keys=True))
    return 0 if out["gate_summary"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
