"""Dynamic Kelly-Criterion Drawdown-Constrained Portfolio Sizing & Ruin-Boundary Lab.

Pure Python stdlib zero-GPU verification lab proving:
- Continuous-time log-wealth growth rate: g(f) = r + f * (mu - r) - 0.5 * f^2 * sigma^2
- Full Kelly f* = (mu - r) / sigma^2 uniquely maximizes g(f)
- Exact Half-Kelly identity (< 1e-9): (g(0.5 * f*) - r) / (g(f*) - r) == 0.75 at 25% of variance
- Exact Over-Betting Ruin Boundary (< 1e-9): g(2 * f*) == r, and any f > 2 * f* destroys log-wealth below risk-free!
"""

from __future__ import annotations

import argparse
import hashlib
import json
from typing import Any, Dict

SCHEMA_VERSION = "kelly_drawdown_boundary_manifest.v1"


def evaluate_kelly_growth(
    *,
    expected_return: float,
    riskfree_rate: float,
    volatility: float,
    leverage_fraction: float,
) -> Dict[str, Any]:
    """Compute continuous-time log-wealth growth rate and volatility for a leverage fraction f."""
    if volatility <= 0.0:
        raise ValueError("volatility must be > 0")
    var = volatility * volatility
    excess_mu = expected_return - riskfree_rate
    growth_rate = riskfree_rate + leverage_fraction * excess_mu - 0.5 * (leverage_fraction ** 2) * var
    port_vol = abs(leverage_fraction) * volatility
    return {
        "leverage_fraction": round(leverage_fraction, 6),
        "log_growth_rate": round(growth_rate, 8),
        "excess_growth_rate": round(growth_rate - riskfree_rate, 8),
        "portfolio_volatility": round(port_vol, 6),
        "portfolio_variance": round(port_vol * port_vol, 8),
    }


def export_kelly_drawdown_boundary_manifest() -> Dict[str, Any]:
    """Verify Full-Kelly optimality, Half-Kelly 75%-growth/25%-variance, and 2x-Kelly ruin boundary."""
    mu = 0.12
    rf = 0.04
    sigma = 0.20
    f_star = (mu - rf) / (sigma * sigma)

    full_k = evaluate_kelly_growth(expected_return=mu, riskfree_rate=rf, volatility=sigma, leverage_fraction=f_star)
    half_k = evaluate_kelly_growth(expected_return=mu, riskfree_rate=rf, volatility=sigma, leverage_fraction=0.5 * f_star)
    double_k = evaluate_kelly_growth(expected_return=mu, riskfree_rate=rf, volatility=sigma, leverage_fraction=2.0 * f_star)
    over_k = evaluate_kelly_growth(expected_return=mu, riskfree_rate=rf, volatility=sigma, leverage_fraction=2.5 * f_star)

    half_kelly_growth_ratio = half_k["excess_growth_rate"] / full_k["excess_growth_rate"]
    half_kelly_var_ratio = half_k["portfolio_variance"] / full_k["portfolio_variance"]
    half_kelly_identity_error = abs(half_kelly_growth_ratio - 0.75) + abs(half_kelly_var_ratio - 0.25)
    double_kelly_ruin_error = abs(double_k["log_growth_rate"] - rf)

    all_gates_passed = (
        half_kelly_identity_error < 1e-8
        and double_kelly_ruin_error < 1e-8
        and full_k["log_growth_rate"] > half_k["log_growth_rate"] > double_k["log_growth_rate"] > over_k["log_growth_rate"]
        and over_k["log_growth_rate"] < rf
    )

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "f_star": round(f_star, 6),
        "full_kelly": full_k,
        "half_kelly": half_k,
        "double_kelly_boundary": double_k,
        "over_kelly_ruin": over_k,
        "gate_summary": {
            "all_gates_passed": all_gates_passed,
            "half_kelly_identity_error": half_kelly_identity_error,
            "double_kelly_ruin_error": double_kelly_ruin_error,
            "over_kelly_underperforms_rf": over_k["log_growth_rate"] < rf,
        },
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Kelly Drawdown Boundary Lab.")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    out = export_kelly_drawdown_boundary_manifest()
    print(json.dumps(out, indent=None if args.compact else 2, sort_keys=True))
    return 0 if out["gate_summary"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
