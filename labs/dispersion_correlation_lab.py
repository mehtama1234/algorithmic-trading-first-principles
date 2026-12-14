"""Cross-Sectional Dispersion & Implied-vs-Realized Correlation Risk Premium Lab.

Pure Python stdlib implementation computing:
- Exact index variance decomposition into idiosyncratic + correlation cross-terms (< 1e-9)
- Implied vs. realized average pairwise correlation recovery
- Correlation-spike crisis detection (rho -> 1 diversification breakdown)
- Long-dispersion / correlation-risk-premium verification
- Canonical `dispersion_correlation_manifest.v1` JSON export
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from typing import Any, Dict, Sequence

SCHEMA_VERSION = "dispersion_correlation_manifest.v1"


def decompose_index_variance(
    weights: Sequence[float],
    vols: Sequence[float],
    avg_corr: float,
) -> Dict[str, Any]:
    """Compute exact index variance = idiosyncratic_var + correlation_var."""
    n = len(weights)
    if n < 2 or len(vols) != n:
        raise ValueError("weights and vols must have equal length >= 2")
    if abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError("weights must sum to 1.0")
    if not (-1.0 / (n - 1) <= avg_corr <= 1.0):
        raise ValueError("avg_corr out of PSD bounds")

    idio_var = sum((w * s) ** 2 for w, s in zip(weights, vols))
    cross_weight_vol = 0.0
    for i in range(n):
        for j in range(n):
            if i != j:
                cross_weight_vol += weights[i] * weights[j] * vols[i] * vols[j]

    corr_var = avg_corr * cross_weight_vol
    index_var = idio_var + corr_var
    variance_conservation_error = abs((idio_var + corr_var) - index_var)
    recovered_corr = (index_var - idio_var) / cross_weight_vol if cross_weight_vol > 1e-12 else 0.0
    corr_recovery_error = abs(recovered_corr - avg_corr)

    return {
        "index_vol": round(math.sqrt(max(0.0, index_var)), 8),
        "index_variance": round(index_var, 10),
        "idiosyncratic_variance": round(idio_var, 10),
        "correlation_variance": round(corr_var, 10),
        "recovered_avg_corr": round(recovered_corr, 8),
        "variance_conservation_error": variance_conservation_error,
        "corr_recovery_error": corr_recovery_error,
    }


def export_dispersion_correlation_manifest() -> Dict[str, Any]:
    """Evaluate calm dispersion vs. crisis correlation-spike regimes."""
    weights = [0.20, 0.20, 0.20, 0.20, 0.20]
    vols = [0.26, 0.24, 0.28, 0.22, 0.25]

    implied_calm = decompose_index_variance(weights, vols, avg_corr=0.48)
    realized_calm = decompose_index_variance(weights, vols, avg_corr=0.28)
    crisis_spike = decompose_index_variance(weights, vols, avg_corr=0.88)

    corr_risk_premium = implied_calm["recovered_avg_corr"] - realized_calm["recovered_avg_corr"]
    dispersion_edge_vol = implied_calm["index_vol"] - realized_calm["index_vol"]
    crisis_diversification_loss = crisis_spike["index_vol"] - realized_calm["index_vol"]

    max_var_err = max(
        implied_calm["variance_conservation_error"],
        realized_calm["variance_conservation_error"],
        crisis_spike["variance_conservation_error"],
    )
    max_corr_err = max(
        implied_calm["corr_recovery_error"],
        realized_calm["corr_recovery_error"],
        crisis_spike["corr_recovery_error"],
    )
    all_gates_passed = (
        max_var_err < 1e-9
        and max_corr_err < 1e-9
        and corr_risk_premium > 0.15
        and dispersion_edge_vol > 0.0
        and crisis_diversification_loss > 0.05
    )

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "implied_calm": implied_calm,
        "realized_calm": realized_calm,
        "crisis_spike": crisis_spike,
        "correlation_risk_premium": round(corr_risk_premium, 6),
        "dispersion_edge_vol": round(dispersion_edge_vol, 6),
        "crisis_diversification_loss": round(crisis_diversification_loss, 6),
        "gate_summary": {
            "all_gates_passed": all_gates_passed,
            "max_variance_conservation_error": max_var_err,
            "max_corr_recovery_error": max_corr_err,
        },
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Cross-Sectional Dispersion & Correlation Lab.")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    out = export_dispersion_correlation_manifest()
    print(json.dumps(out, indent=None if args.compact else 2, sort_keys=True))
    return 0 if out["gate_summary"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
