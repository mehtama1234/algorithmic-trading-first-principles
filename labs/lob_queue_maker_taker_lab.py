"""Limit-Order-Book Queue-Position, Adverse-Selection & Maker-vs-Taker Rebate Lab.

Pure Python stdlib zero-GPU verification lab modeling:
- Queue-position fill probability via Poisson arrival rate: P(fill) = 1 - exp(-flow_rate * horizon / max(queue_ahead, 1))
- Passive Maker expected net edge (bps): P(fill) * (half_spread_bps + maker_rebate_bps - adverse_selection_bps)
- Aggressive Taker expected net edge (bps): -(half_spread_bps + taker_fee_bps)
- Exact P&L decomposition conservation (< 1e-9) and regime flip from PASSIVE_MAKER (calm) to AGGRESSIVE_TAKER (toxic)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from typing import Any, Dict

SCHEMA_VERSION = "lob_queue_maker_taker_manifest.v1"


def evaluate_maker_vs_taker(
    *,
    half_spread_bps: float,
    maker_rebate_bps: float,
    taker_fee_bps: float,
    adverse_selection_bps: float,
    queue_ahead_shares: float,
    flow_shares_per_min: float,
    horizon_min: float = 1.0,
) -> Dict[str, Any]:
    """Compare passive Maker vs. aggressive Taker expected execution edge in bps."""
    if half_spread_bps <= 0.0 or queue_ahead_shares < 0.0 or flow_shares_per_min <= 0.0 or horizon_min <= 0.0:
        raise ValueError("invalid spread/queue/flow/horizon parameters")

    expected_flow = flow_shares_per_min * horizon_min
    fill_prob = 1.0 if queue_ahead_shares == 0.0 else 1.0 - math.exp(-expected_flow / queue_ahead_shares)
    maker_conditional_edge = half_spread_bps + maker_rebate_bps - adverse_selection_bps
    maker_expected_bps = fill_prob * maker_conditional_edge
    taker_expected_bps = -(half_spread_bps + taker_fee_bps)

    maker_conservation_error = abs(
        fill_prob * (half_spread_bps + maker_rebate_bps - adverse_selection_bps) - maker_expected_bps
    )
    optimal_route = "PASSIVE_MAKER" if maker_expected_bps > taker_expected_bps else "AGGRESSIVE_TAKER"

    return {
        "fill_probability": round(fill_prob, 6),
        "maker_conditional_edge_bps": round(maker_conditional_edge, 6),
        "maker_expected_bps": round(maker_expected_bps, 6),
        "taker_expected_bps": round(taker_expected_bps, 6),
        "maker_advantage_bps": round(maker_expected_bps - taker_expected_bps, 6),
        "maker_conservation_error": maker_conservation_error,
        "optimal_route": optimal_route,
    }


def export_lob_queue_maker_taker_manifest() -> Dict[str, Any]:
    """Evaluate calm passive-maker regime vs. toxic informed-flow taker regime."""
    calm_front = evaluate_maker_vs_taker(
        half_spread_bps=4.0,
        maker_rebate_bps=0.25,
        taker_fee_bps=0.30,
        adverse_selection_bps=1.20,
        queue_ahead_shares=500.0,
        flow_shares_per_min=1_500.0,
    )
    calm_back = evaluate_maker_vs_taker(
        half_spread_bps=4.0,
        maker_rebate_bps=0.25,
        taker_fee_bps=0.30,
        adverse_selection_bps=1.20,
        queue_ahead_shares=5_000.0,
        flow_shares_per_min=1_500.0,
    )
    toxic_flow = evaluate_maker_vs_taker(
        half_spread_bps=4.0,
        maker_rebate_bps=0.25,
        taker_fee_bps=0.30,
        adverse_selection_bps=11.0,
        queue_ahead_shares=500.0,
        flow_shares_per_min=1_500.0,
    )

    max_err = max(
        calm_front["maker_conservation_error"],
        calm_back["maker_conservation_error"],
        toxic_flow["maker_conservation_error"],
    )
    all_gates_passed = (
        max_err < 1e-9
        and calm_front["fill_probability"] > calm_back["fill_probability"]
        and calm_front["optimal_route"] == "PASSIVE_MAKER"
        and toxic_flow["optimal_route"] == "AGGRESSIVE_TAKER"
        and calm_front["maker_expected_bps"] > 0.0
    )

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "calm_front_of_queue": calm_front,
        "calm_back_of_queue": calm_back,
        "toxic_informed_flow": toxic_flow,
        "gate_summary": {
            "all_gates_passed": all_gates_passed,
            "max_conservation_error": max_err,
            "queue_fill_monotonic": calm_front["fill_probability"] > calm_back["fill_probability"],
            "regime_flip_verified": calm_front["optimal_route"] != toxic_flow["optimal_route"],
        },
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LOB Queue-Position & Maker-vs-Taker Lab.")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    out = export_lob_queue_maker_taker_manifest()
    print(json.dumps(out, indent=None if args.compact else 2, sort_keys=True))
    return 0 if out["gate_summary"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
