"""GARCH(1,1) Volatility-Clustering Persistence, Unconditional-Variance & Forecast Lab.

Pure Python stdlib zero-GPU verification lab proving:
- Stationary GARCH(1,1): h_{t+1} = omega + alpha * r_t^2 + beta * h_t with persistence p = alpha + beta < 1
- Exact unconditional long-run variance conservation (< 1e-9): long_run_var == omega / (1 - alpha - beta)
- Exact multi-step conditional variance forecast conservation (< 1e-9):
  E[h_{t+k}] - long_run_var == p^k * (h_t - long_run_var)
- Monotonic variance shock decay from a crisis vol spike back to unconditional variance with
  exact half-life = ln(0.5) / ln(alpha + beta).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from typing import Any, Dict, List

SCHEMA_VERSION = "garch_volatility_clustering_manifest.v1"


def forecast_garch11_variance(
    *,
    omega: float,
    alpha: float,
    beta: float,
    initial_var: float,
    horizon_days: int = 60,
) -> Dict[str, Any]:
    """Compute exact GARCH(1,1) long-run variance, half-life, and multi-step variance forecasts."""
    persistence = alpha + beta
    if omega <= 0.0 or alpha < 0.0 or beta < 0.0 or not (0.0 < persistence < 1.0) or initial_var <= 0.0:
        raise ValueError("invalid stationary GARCH(1,1) parameters")

    long_run_var = omega / (1.0 - persistence)
    unconditional_identity_error = abs(omega + persistence * long_run_var - long_run_var)
    half_life_days = math.log(0.5) / math.log(persistence)

    recursive_h = initial_var
    max_forecast_err = 0.0
    forecasts: List[float] = []
    for k in range(1, horizon_days + 1):
        recursive_h = omega + persistence * recursive_h
        closed_form_h = long_run_var + (persistence ** k) * (initial_var - long_run_var)
        err = abs(recursive_h - closed_form_h)
        if err > max_forecast_err:
            max_forecast_err = err
        forecasts.append(recursive_h)

    monotonic_decay = all(forecasts[i + 1] <= forecasts[i] + 1e-12 for i in range(len(forecasts) - 1)) if initial_var > long_run_var else True

    return {
        "persistence": round(persistence, 6),
        "long_run_daily_var": round(long_run_var, 8),
        "long_run_annual_vol": round(math.sqrt(long_run_var * 252.0), 6),
        "initial_annual_vol": round(math.sqrt(initial_var * 252.0), 6),
        "terminal_annual_vol": round(math.sqrt(forecasts[-1] * 252.0), 6),
        "half_life_days": round(half_life_days, 4),
        "unconditional_identity_error": unconditional_identity_error,
        "max_forecast_conservation_error": max_forecast_err,
        "monotonic_shock_decay": monotonic_decay,
    }


def export_garch_volatility_clustering_manifest() -> Dict[str, Any]:
    """Verify GARCH(1,1) crisis-shock mean reversion and exact algebraic conservation."""
    # Typical S&P 500 daily GARCH(1,1): omega=2e-6, alpha=0.09, beta=0.89 -> persistence=0.98, lr_vol~15.87%
    res = forecast_garch11_variance(
        omega=2e-6,
        alpha=0.09,
        beta=0.89,
        initial_var=(0.45 ** 2) / 252.0,  # 45% annualized vol crisis spike
        horizon_days=60,
    )
    all_gates_passed = (
        res["unconditional_identity_error"] < 1e-9
        and res["max_forecast_conservation_error"] < 1e-9
        and res["monotonic_shock_decay"]
        and res["terminal_annual_vol"] < res["initial_annual_vol"]
    )
    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "crisis_spike_forecast": res,
        "gate_summary": {
            "all_gates_passed": all_gates_passed,
            "unconditional_identity_error": res["unconditional_identity_error"],
            "max_forecast_conservation_error": res["max_forecast_conservation_error"],
        },
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run GARCH(1,1) Volatility Clustering Lab.")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    out = export_garch_volatility_clustering_manifest()
    print(json.dumps(out, indent=None if args.compact else 2, sort_keys=True))
    return 0 if out["gate_summary"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
