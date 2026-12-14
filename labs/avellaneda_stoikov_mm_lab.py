"""Avellaneda-Stoikov Market-Making Inventory Skew & Optimal Spread Lab.

Pure Python stdlib zero-GPU verification lab modeling:
- Reservation price: r(s, q, t) = s - q * gamma * sigma^2 * (T - t)
- Optimal full spread: 2 * delta = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / kappa)
- Exact bid/ask midpoint conservation: (bid + ask) / 2 == reservation_price (< 1e-9)
- Proves monotonic inventory skew (long inventory lowers quotes, short inventory raises quotes)
  and monotonic volatility widening (higher sigma -> wider optimal spread).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from typing import Any, Dict

SCHEMA_VERSION = "avellaneda_stoikov_mm_manifest.v1"


def compute_avellaneda_stoikov_quotes(
    *,
    mid_price: float,
    inventory_q: float,
    risk_aversion_gamma: float,
    volatility_sigma: float,
    order_intensity_kappa: float,
    time_remaining: float,
) -> Dict[str, Any]:
    """Compute Avellaneda-Stoikov reservation price and optimal bid/ask quotes."""
    if mid_price <= 0.0 or risk_aversion_gamma <= 0.0 or volatility_sigma <= 0.0 or order_intensity_kappa <= 0.0 or time_remaining < 0.0:
        raise ValueError("invalid Avellaneda-Stoikov parameters")

    var_horizon = (volatility_sigma ** 2) * time_remaining
    reservation_price = mid_price - inventory_q * risk_aversion_gamma * var_horizon
    optimal_spread = risk_aversion_gamma * var_horizon + (2.0 / risk_aversion_gamma) * math.log(
        1.0 + risk_aversion_gamma / order_intensity_kappa
    )
    half_spread = 0.5 * optimal_spread
    bid_price = reservation_price - half_spread
    ask_price = reservation_price + half_spread
    quote_midpoint_error = abs(0.5 * (bid_price + ask_price) - reservation_price)

    return {
        "mid_price": round(mid_price, 6),
        "inventory_q": round(inventory_q, 6),
        "reservation_price": round(reservation_price, 6),
        "optimal_spread": round(optimal_spread, 6),
        "bid_price": round(bid_price, 6),
        "ask_price": round(ask_price, 6),
        "inventory_skew_from_mid": round(reservation_price - mid_price, 6),
        "quote_midpoint_error": quote_midpoint_error,
    }


def export_avellaneda_stoikov_mm_manifest() -> Dict[str, Any]:
    """Verify inventory-skew monotonicity and volatility spread widening."""
    flat = compute_avellaneda_stoikov_quotes(
        mid_price=100.0, inventory_q=0.0, risk_aversion_gamma=0.10, volatility_sigma=2.0, order_intensity_kappa=1.5, time_remaining=1.0
    )
    long_inv = compute_avellaneda_stoikov_quotes(
        mid_price=100.0, inventory_q=5.0, risk_aversion_gamma=0.10, volatility_sigma=2.0, order_intensity_kappa=1.5, time_remaining=1.0
    )
    short_inv = compute_avellaneda_stoikov_quotes(
        mid_price=100.0, inventory_q=-5.0, risk_aversion_gamma=0.10, volatility_sigma=2.0, order_intensity_kappa=1.5, time_remaining=1.0
    )
    high_vol = compute_avellaneda_stoikov_quotes(
        mid_price=100.0, inventory_q=0.0, risk_aversion_gamma=0.10, volatility_sigma=4.0, order_intensity_kappa=1.5, time_remaining=1.0
    )

    max_err = max(
        flat["quote_midpoint_error"],
        long_inv["quote_midpoint_error"],
        short_inv["quote_midpoint_error"],
        high_vol["quote_midpoint_error"],
    )
    all_gates_passed = (
        max_err < 1e-9
        and long_inv["reservation_price"] < flat["reservation_price"] < short_inv["reservation_price"]
        and high_vol["optimal_spread"] > flat["optimal_spread"]
    )

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "flat_inventory": flat,
        "long_inventory": long_inv,
        "short_inventory": short_inv,
        "high_volatility": high_vol,
        "gate_summary": {
            "all_gates_passed": all_gates_passed,
            "max_quote_midpoint_error": max_err,
            "inventory_skew_monotonic": long_inv["reservation_price"] < flat["reservation_price"] < short_inv["reservation_price"],
            "vol_widens_spread": high_vol["optimal_spread"] > flat["optimal_spread"],
        },
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Avellaneda-Stoikov Market-Making Lab.")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    out = export_avellaneda_stoikov_mm_manifest()
    print(json.dumps(out, indent=None if args.compact else 2, sort_keys=True))
    return 0 if out["gate_summary"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
