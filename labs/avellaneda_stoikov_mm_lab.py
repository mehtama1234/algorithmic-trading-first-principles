"""Avellaneda-Stoikov Optimal Market-Making Inventory & Reservation-Price Lab (v160 wave).

Implements closed-form Avellaneda-Stoikov (2008) market-making quotes in pure Python stdlib:
    r(s, q, t) = s - q * gamma * sigma^2 * (T - t)
    delta = 0.5 * gamma * sigma^2 * (T - t) + (1 / gamma) * ln(1 + gamma / k)
    bid = r - delta,  ask = r + delta
Verifies exact midpoint/spread conservation (< 1e-12), zero-inventory symmetry, and strict inventory-skew monotonicity.
"""

from __future__ import annotations

import math
from typing import Any


def compute_avellaneda_stoikov_quotes(
    mid_price: float = 100.0,
    inventory: float = 0.0,
    gamma: float = 0.10,
    sigma: float = 2.0,
    time_remaining: float = 0.5,
    order_intensity_k: float = 1.5,
) -> dict[str, Any]:
    """Compute Avellaneda-Stoikov reservation price, optimal half-spread, and bid/ask quotes."""
    if mid_price <= 0.0 or gamma <= 0.0 or sigma <= 0.0 or time_remaining < 0.0 or order_intensity_k <= 0.0:
        raise ValueError("Invalid Avellaneda-Stoikov parameters")

    reservation_price = mid_price - inventory * gamma * (sigma ** 2) * time_remaining
    half_spread = 0.5 * gamma * (sigma ** 2) * time_remaining + (1.0 / gamma) * math.log(1.0 + gamma / order_intensity_k)
    bid = reservation_price - half_spread
    ask = reservation_price + half_spread

    mid_err = abs(0.5 * (bid + ask) - reservation_price)
    spread_err = abs((ask - bid) - 2.0 * half_spread)

    return {
        "reservation_price": reservation_price,
        "half_spread": half_spread,
        "bid": bid,
        "ask": ask,
        "midpoint_conservation_error": mid_err,
        "spread_conservation_error": spread_err,
    }


def export_avellaneda_stoikov_manifest() -> dict[str, Any]:
    """Sweep inventory q across 4 levels and verify exact quote conservation & skew monotonicity."""
    inventories = [-10.0, 0.0, 10.0, 25.0]
    runs = [compute_avellaneda_stoikov_quotes(inventory=q) for q in inventories]

    max_mid_err = max(r["midpoint_conservation_error"] for r in runs)
    max_spread_err = max(r["spread_conservation_error"] for r in runs)
    zero_inv_sym_err = abs(runs[1]["reservation_price"] - 100.0)

    r_prices = [r["reservation_price"] for r in runs]
    skew_monotone = all(r_prices[i + 1] < r_prices[i] for i in range(len(r_prices) - 1))

    cons_ok = max_mid_err < 1e-12 and max_spread_err < 1e-12
    sym_ok = zero_inv_sym_err < 1e-12
    all_gates = cons_ok and sym_ok and skew_monotone

    return {
        "schema_version": "algo_labs.avellaneda_stoikov_manifest.v1",
        "reservation_price_ladder": [round(x, 6) for x in r_prices],
        "max_quote_conservation_error": max(max_mid_err, max_spread_err),
        "zero_inventory_symmetry_error": zero_inv_sym_err,
        "gate_summary": {
            "quote_midpoint_spread_conserved": cons_ok,
            "zero_inventory_symmetric": sym_ok,
            "inventory_skew_monotone": skew_monotone,
            "all_gates_passed": all_gates,
        },
    }
