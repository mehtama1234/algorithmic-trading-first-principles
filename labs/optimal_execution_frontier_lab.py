"""Optimal Execution Scheduling & Almgren-Chriss Efficient Frontier Lab.

Pure Python stdlib implementation computing:
- Exact closed-form Almgren-Chriss liquidation trajectories across risk-aversion lambdas
- Exact share-schedule conservation: sum(trade_list) == total_shares (< 1e-9)
- Strict Pareto frontier monotonicity: higher urgency lowers timing variance while
  increasing expected temporary impact cost
- Canonical `execution_frontier_manifest.v1` JSON export
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from typing import Any, Dict, List

SCHEMA_VERSION = "execution_frontier_manifest.v1"


def compute_almgren_chriss_schedule(
    total_shares: float,
    steps: int,
    *,
    daily_vol: float = 0.02,
    perm_impact_gamma: float = 2.5e-7,
    temp_impact_eta: float = 2.5e-6,
    risk_aversion_lambda: float = 1e-6,
    tau: float = 1.0,
) -> Dict[str, Any]:
    """Compute exact closed-form Almgren-Chriss trajectory and E[Cost], Var[Cost]."""
    if total_shares <= 0.0 or steps < 2:
        raise ValueError("total_shares must be > 0 and steps >= 2")

    eta_tilde = max(1e-12, temp_impact_eta - 0.5 * perm_impact_gamma * tau)
    if risk_aversion_lambda <= 1e-15:
        # TWAP limit
        trades = [total_shares / steps] * steps
        holdings = [total_shares * (steps - k) / steps for k in range(steps + 1)]
    else:
        kappa_tilde_sq = (risk_aversion_lambda * (daily_vol ** 2)) / eta_tilde
        kappa = math.acosh(1.0 + 0.5 * kappa_tilde_sq * (tau ** 2)) / tau
        t_total = steps * tau
        denom = math.sinh(kappa * t_total)
        holdings = [total_shares * math.sinh(kappa * (t_total - k * tau)) / denom for k in range(steps + 1)]
        trades = [holdings[k] - holdings[k + 1] for k in range(steps)]

    share_conservation_error = abs(sum(trades) - total_shares)
    perm_cost = 0.5 * perm_impact_gamma * (total_shares ** 2)
    temp_cost = sum(temp_impact_eta * (n_k ** 2) / tau for n_k in trades)
    expected_cost = perm_cost + temp_cost
    cost_variance = sum((daily_vol ** 2) * tau * (holdings[k] ** 2) for k in range(1, steps))

    return {
        "risk_aversion_lambda": risk_aversion_lambda,
        "steps": steps,
        "total_shares": total_shares,
        "first_slice_pct": round(trades[0] / total_shares, 6),
        "expected_cost_usd": round(expected_cost, 6),
        "cost_std_usd": round(math.sqrt(max(0.0, cost_variance)), 6),
        "cost_variance": round(cost_variance, 6),
        "share_conservation_error": share_conservation_error,
    }


def export_execution_frontier_manifest(total_shares: float = 500_000.0, steps: int = 10) -> Dict[str, Any]:
    """Generate the Almgren-Chriss Pareto frontier from TWAP to urgent liquidation."""
    lambdas = [0.0, 1e-7, 1e-6, 5e-6, 2e-5]
    points: List[Dict[str, Any]] = [
        compute_almgren_chriss_schedule(total_shares, steps, risk_aversion_lambda=lam)
        for lam in lambdas
    ]

    costs = [p["expected_cost_usd"] for p in points]
    stds = [p["cost_std_usd"] for p in points]
    cost_monotone = all(costs[i + 1] >= costs[i] - 1e-6 for i in range(len(costs) - 1))
    std_monotone = all(stds[i + 1] <= stds[i] + 1e-6 for i in range(len(stds) - 1))
    max_cons_err = max(p["share_conservation_error"] for p in points)
    all_gates_passed = cost_monotone and std_monotone and max_cons_err < 1e-9 and points[-1]["first_slice_pct"] > points[0]["first_slice_pct"]

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "total_shares": total_shares,
        "steps": steps,
        "frontier_points": points,
        "gate_summary": {
            "all_gates_passed": all_gates_passed,
            "cost_monotone_increasing": cost_monotone,
            "risk_monotone_decreasing": std_monotone,
            "max_share_conservation_error": max_cons_err,
        },
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Almgren-Chriss Optimal Execution Frontier Lab.")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    out = export_execution_frontier_manifest()
    print(json.dumps(out, indent=None if args.compact else 2, sort_keys=True))
    return 0 if out["gate_summary"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
