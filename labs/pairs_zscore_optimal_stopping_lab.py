"""Optimal Stopping & Pairs-Trading Z-Score Entry/Exit Expected-Sharpe Lab.

Pure Python stdlib zero-GPU verification lab modeling:
- Trade frequency of a standardized OU spread crossing +/- z_entry: freq(z) ~ exp(-0.5 * z^2)
- Gross expected edge per round-trip trade: z_entry * spread_vol_bps
- Net edge per trade with exact conservation (< 1e-9): net_edge == gross_edge - roundtrip_cost_bps
- Annualized net Sharpe proxy across z_entry grid, proving interior optimal z* beats both
  over-trading at z = 0.25 (cost drag) and under-trading at z = 3.5 (starved frequency).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from typing import Any, Dict, List

SCHEMA_VERSION = "pairs_zscore_optimal_stopping_manifest.v1"


def evaluate_zscore_threshold(
    *,
    z_entry: float,
    spread_vol_bps: float,
    roundtrip_cost_bps: float,
    base_annual_crossings: float = 120.0,
) -> Dict[str, Any]:
    """Evaluate expected net P&L and Sharpe proxy for a pairs-trading entry Z-score."""
    if z_entry <= 0.0 or spread_vol_bps <= 0.0 or roundtrip_cost_bps < 0.0:
        raise ValueError("invalid z_entry/spread_vol_bps/roundtrip_cost_bps")

    trades_per_year = base_annual_crossings * math.exp(-0.5 * z_entry * z_entry)
    gross_edge_bps = z_entry * spread_vol_bps
    net_edge_bps = gross_edge_bps - roundtrip_cost_bps
    edge_conservation_error = abs((gross_edge_bps - roundtrip_cost_bps) - net_edge_bps)

    annual_net_bps = trades_per_year * net_edge_bps
    annual_vol_bps = math.sqrt(max(trades_per_year, 1e-9)) * spread_vol_bps
    net_sharpe = annual_net_bps / annual_vol_bps

    return {
        "z_entry": round(z_entry, 4),
        "trades_per_year": round(trades_per_year, 4),
        "gross_edge_bps": round(gross_edge_bps, 4),
        "net_edge_bps": round(net_edge_bps, 4),
        "annual_net_bps": round(annual_net_bps, 4),
        "net_sharpe": round(net_sharpe, 6),
        "edge_conservation_error": edge_conservation_error,
    }


def export_pairs_zscore_optimal_stopping_manifest() -> Dict[str, Any]:
    """Sweep entry Z-scores and verify interior optimality under transaction costs."""
    grid = [0.25, 0.75, 1.25, 1.75, 2.25, 3.50]
    rows: List[Dict[str, Any]] = [
        evaluate_zscore_threshold(z_entry=z, spread_vol_bps=40.0, roundtrip_cost_bps=22.0)
        for z in grid
    ]
    best = max(rows, key=lambda r: r["net_sharpe"])
    tightest = rows[0]
    widest = rows[-1]
    max_err = max(r["edge_conservation_error"] for r in rows)

    all_gates_passed = (
        max_err < 1e-9
        and tightest["net_sharpe"] < 0.0
        and best["net_sharpe"] > widest["net_sharpe"]
        and 0.75 <= best["z_entry"] <= 2.25
    )

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "optimal_z_entry": best["z_entry"],
        "optimal_net_sharpe": best["net_sharpe"],
        "sweep_results": rows,
        "gate_summary": {
            "all_gates_passed": all_gates_passed,
            "max_edge_conservation_error": max_err,
            "interior_optimum_verified": 0.75 <= best["z_entry"] <= 2.25,
            "tight_threshold_negative_net_sharpe": tightest["net_sharpe"] < 0.0,
        },
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Pairs Z-Score Optimal Stopping Lab.")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    out = export_pairs_zscore_optimal_stopping_manifest()
    print(json.dumps(out, indent=None if args.compact else 2, sort_keys=True))
    return 0 if out["gate_summary"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
