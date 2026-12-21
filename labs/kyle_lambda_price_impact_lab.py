"""Kyle (1985) Lambda Price-Impact & Informed-Order-Flow Equilibrium Lab (v160 wave).

Implements closed-form Kyle (1985) single-auction market-microstructure equilibrium in pure Python stdlib:
    beta   = sigma_u / sigma_v              (informed trader intensity)
    lambda = sigma_v / (2 * sigma_u)        (market maker price impact)
    2 * beta * lambda == 1.0                (exact Kyle equilibrium invariant)
    Var(v | y) == 0.5 * sigma_v^2           (exact 50% price-discovery conservation)
Verifies exact invariants (< 1e-12) and strict noise-trader depth monotonicity.
"""

from __future__ import annotations

import math
from typing import Any


def compute_kyle_equilibrium(
    sigma_v: float = 2.0,
    sigma_u: float = 100.0,
) -> dict[str, Any]:
    """Compute Kyle (1985) equilibrium beta, lambda, market depth, and posterior variance."""
    if sigma_v <= 0.0 or sigma_u <= 0.0:
        raise ValueError("sigma_v and sigma_u must be > 0")

    beta = sigma_u / sigma_v
    kyle_lambda = sigma_v / (2.0 * sigma_u)
    market_depth = 1.0 / kyle_lambda
    expected_informed_profit = 0.5 * sigma_v * sigma_u

    # Exact Kyle invariants
    product_invariant_err = abs(2.0 * beta * kyle_lambda - 1.0)
    # Posterior variance Var(v | y) = sigma_v^2 - lambda * beta * sigma_v^2
    var_v = sigma_v ** 2
    posterior_var = var_v - kyle_lambda * beta * var_v
    info_revelation_err = abs(posterior_var - 0.5 * var_v)

    return {
        "beta": beta,
        "kyle_lambda": kyle_lambda,
        "market_depth": market_depth,
        "expected_informed_profit": expected_informed_profit,
        "posterior_variance": posterior_var,
        "product_invariant_error": product_invariant_err,
        "info_revelation_error": info_revelation_err,
    }


def export_kyle_lambda_manifest() -> dict[str, Any]:
    """Sweep noise-trader volume sigma_u and verify Kyle conservation & depth monotonicity."""
    sigma_u_grid = [50.0, 100.0, 200.0, 400.0]
    runs = [compute_kyle_equilibrium(sigma_v=2.0, sigma_u=su) for su in sigma_u_grid]

    max_prod_err = max(r["product_invariant_error"] for r in runs)
    max_info_err = max(r["info_revelation_error"] for r in runs)
    lambdas = [r["kyle_lambda"] for r in runs]
    depths = [r["market_depth"] for r in runs]

    prod_ok = max_prod_err < 1e-12
    info_ok = max_info_err < 1e-12
    depth_monotone = all(depths[i + 1] > depths[i] for i in range(len(runs) - 1))
    lambda_monotone = all(lambdas[i + 1] < lambdas[i] for i in range(len(runs) - 1))
    all_gates = prod_ok and info_ok and depth_monotone and lambda_monotone

    return {
        "schema_version": "algo_labs.kyle_lambda_manifest.v1",
        "kyle_lambda_ladder": [round(x, 6) for x in lambdas],
        "market_depth_ladder": [round(x, 4) for x in depths],
        "max_product_invariant_error": max_prod_err,
        "max_info_revelation_error": max_info_err,
        "gate_summary": {
            "kyle_product_invariant_conserved": prod_ok,
            "half_variance_revelation_conserved": info_ok,
            "depth_strictly_increasing_with_noise": depth_monotone,
            "lambda_strictly_decreasing_with_noise": lambda_monotone,
            "all_gates_passed": all_gates,
        },
    }
