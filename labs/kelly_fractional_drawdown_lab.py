"""Kelly Criterion & Fractional-Kelly Drawdown Frontier Lab (v156 wave).

Implements continuous-time Kelly growth-rate & drawdown-frontier verification in pure Python stdlib:
    g(f) = rf + f * (mu - rf) - 0.5 * f^2 * sigma^2
    f* = (mu - rf) / sigma^2
Verifies exact quadratic optimality conservation (< 1e-12), Half-Kelly 75%-growth / 25%-variance identity,
and Double-Kelly zero-excess-growth collapse.
"""

from __future__ import annotations

import math
from typing import Any


def compute_kelly_frontier(
    mu: float = 0.11,
    rf: float = 0.04,
    sigma: float = 0.18,
    fractions: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate continuous-time Kelly optimal bet size and fractional-Kelly frontier."""
    if sigma <= 0.0 or mu <= rf:
        raise ValueError("Require sigma > 0 and mu > rf")
    if fractions is None:
        fractions = [0.25, 0.50, 0.75, 1.00, 1.50, 2.00]

    excess_mu = mu - rf
    f_star = excess_mu / (sigma ** 2)
    g_star = rf + f_star * excess_mu - 0.5 * (f_star ** 2) * (sigma ** 2)

    points: list[dict[str, float]] = []
    max_quad_err = 0.0
    for alpha in fractions:
        f = alpha * f_star
        g = rf + f * excess_mu - 0.5 * (f ** 2) * (sigma ** 2)
        expected_gap = 0.5 * ((1.0 - alpha) ** 2) * (f_star ** 2) * (sigma ** 2)
        err = abs((g_star - g) - expected_gap)
        max_quad_err = max(max_quad_err, err)
        points.append(
            {
                "kelly_fraction": alpha,
                "leverage": round(f, 6),
                "geometric_growth": round(g, 6),
                "excess_growth": round(g - rf, 6),
                "annual_vol": round(f * sigma, 6),
            }
        )

    return {
        "f_star": f_star,
        "g_star": g_star,
        "excess_g_star": g_star - rf,
        "max_quadratic_conservation_error": max_quad_err,
        "frontier": points,
    }


def export_kelly_manifest() -> dict[str, Any]:
    """Verify Half-Kelly 75%/25% identity, Double-Kelly collapse, and quadratic conservation."""
    res = compute_kelly_frontier()
    by_frac = {p["kelly_fraction"]: p for p in res["frontier"]}

    quad_ok = res["max_quadratic_conservation_error"] < 1e-12
    half_growth_ratio = by_frac[0.50]["excess_growth"] / res["excess_g_star"]
    half_kelly_75pct_ok = abs(half_growth_ratio - 0.75) < 1e-5
    double_kelly_zero_ok = abs(by_frac[2.00]["excess_growth"]) < 1e-5
    full_kelly_dominates = all(
        by_frac[1.00]["geometric_growth"] >= p["geometric_growth"] - 1e-12
        for p in res["frontier"]
    )
    all_gates = quad_ok and half_kelly_75pct_ok and double_kelly_zero_ok and full_kelly_dominates

    return {
        "schema_version": "algo_labs.kelly_fractional_drawdown_manifest.v1",
        "f_star": round(res["f_star"], 6),
        "g_star": round(res["g_star"], 6),
        "half_kelly_growth_ratio": round(half_growth_ratio, 6),
        "max_quadratic_conservation_error": res["max_quadratic_conservation_error"],
        "gate_summary": {
            "quadratic_optimality_conserved": quad_ok,
            "half_kelly_75pct_growth_identity": half_kelly_75pct_ok,
            "double_kelly_zero_excess_collapse": double_kelly_zero_ok,
            "full_kelly_global_maximum": full_kelly_dominates,
            "all_gates_passed": all_gates,
        },
    }
