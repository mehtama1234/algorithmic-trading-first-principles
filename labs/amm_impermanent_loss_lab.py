"""Constant-Product AMM (Uniswap) Impermanent-Loss & Reciprocal-Symmetry Lab (v176 wave).

Implements exact constant-product AMM analytics in pure Python stdlib:
    x_1 * y_1 == x_0 * y_0 == k                   (constant-product invariant conservation)
    IL(r) == 2*sqrt(r) / (1 + r) - 1              (exact impermanent-loss identity)
    IL(r) == IL(1/r)                              (exact reciprocal symmetry conservation)
Verifies all invariants (< 1e-9 / 1e-12) and strict IL deepening as price diverges from 1.0.
"""

from __future__ import annotations

import math
from typing import Any


def compute_amm_impermanent_loss(
    price_ratio: float = 2.0,
    initial_x: float = 100.0,
    initial_price: float = 2000.0,
) -> dict[str, Any]:
    """Compute constant-product AMM reserves, LP vs. HODL value, and exact IL conservation."""
    if price_ratio <= 0.0 or initial_x <= 0.0 or initial_price <= 0.0:
        raise ValueError("price_ratio, initial_x, and initial_price must be > 0")

    initial_y = initial_x * initial_price
    k = initial_x * initial_y
    new_price = initial_price * price_ratio

    # Arbitraged constant-product reserves at new_price
    new_x = math.sqrt(k / new_price)
    new_y = math.sqrt(k * new_price)
    k_conservation_error = abs(new_x * new_y - k) / k

    v_lp = new_x * new_price + new_y
    v_hodl = initial_x * new_price + initial_y
    il_empirical = (v_lp / v_hodl) - 1.0
    il_formula = (2.0 * math.sqrt(price_ratio)) / (1.0 + price_ratio) - 1.0
    il_identity_error = abs(il_empirical - il_formula)

    return {
        "price_ratio": price_ratio,
        "v_lp": v_lp,
        "v_hodl": v_hodl,
        "impermanent_loss": il_formula,
        "k_conservation_error": k_conservation_error,
        "il_identity_error": il_identity_error,
    }


def export_amm_impermanent_loss_manifest() -> dict[str, Any]:
    """Verify constant-product conservation, zero-IL at r=1, reciprocal symmetry, and monotonicity."""
    ratios = [1.0, 1.5, 2.0, 4.0]
    runs = [compute_amm_impermanent_loss(price_ratio=r) for r in ratios]
    inv_2 = compute_amm_impermanent_loss(price_ratio=0.5)

    max_k_err = max(r["k_conservation_error"] for r in runs)
    max_il_err = max(r["il_identity_error"] for r in runs)
    zero_il_err = abs(runs[0]["impermanent_loss"])
    recip_sym_err = abs(runs[2]["impermanent_loss"] - inv_2["impermanent_loss"])

    ils = [r["impermanent_loss"] for r in runs]
    il_monotone = all(ils[i + 1] < ils[i] for i in range(len(runs) - 1))

    k_ok = max_k_err < 1e-12
    il_ok = max_il_err < 1e-12
    zero_ok = zero_il_err < 1e-12
    sym_ok = recip_sym_err < 1e-12
    all_gates = k_ok and il_ok and zero_ok and sym_ok and il_monotone

    return {
        "schema_version": "algo_labs.amm_impermanent_loss_manifest.v1",
        "il_ladder": [round(x, 6) for x in ils],
        "max_conservation_error": max(max_k_err, max_il_err, zero_il_err, recip_sym_err),
        "gate_summary": {
            "constant_product_k_conserved": k_ok,
            "il_closed_form_conserved": il_ok,
            "zero_il_at_unit_ratio": zero_ok,
            "reciprocal_symmetry_conserved": sym_ok,
            "il_strictly_deepens_with_divergence": il_monotone,
            "all_gates_passed": all_gates,
        },
    }
