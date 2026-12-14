"""Statistical-Arbitrage Ornstein-Uhlenbeck Half-Life & Mean-Reversion Lab.

Pure Python stdlib zero-GPU verification lab modeling:
- Discrete AR(1) OLS estimation on spread series: x_{t+1} = alpha + phi * x_t + eps_t
- Continuous-time OU mapping: theta = -ln(phi), half_life = ln(2) / theta
- Exact OU half-life identity conservation (< 1e-9): exp(-theta * half_life) == 0.5
- Distinguishes a genuine mean-reverting spread (TRADE_MEAN_REVERTING) from a random-walk decoy
  (REJECT_NON_STATIONARY_DECOY).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from typing import Any, Dict, List

SCHEMA_VERSION = "ou_mean_reversion_manifest.v1"


def fit_ou_half_life(series: List[float], max_tradable_half_life: float = 30.0) -> Dict[str, Any]:
    """Fit discrete AR(1) -> OU mean-reversion speed theta and half-life."""
    if len(series) < 20:
        raise ValueError("series must have at least 20 observations")

    x_prev = series[:-1]
    x_next = series[1:]
    n = len(x_prev)
    mean_x = sum(x_prev) / n
    mean_y = sum(x_next) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_prev, x_next))
    var = sum((x - mean_x) ** 2 for x in x_prev)
    if var <= 1e-12:
        raise ValueError("series variance must be > 0")

    phi = cov / var
    alpha = mean_y - phi * mean_x

    if 0.0 < phi < 0.995:
        theta = -math.log(phi)
        half_life = math.log(2.0) / theta
        mu = alpha / (1.0 - phi)
        half_life_identity_error = abs(math.exp(-theta * half_life) - 0.5)
        verdict = "TRADE_MEAN_REVERTING" if half_life <= max_tradable_half_life else "REJECT_TOO_SLOW"
    else:
        theta = 0.0
        half_life = 9999.0
        mu = mean_x
        half_life_identity_error = 0.0
        verdict = "REJECT_NON_STATIONARY_DECOY"

    return {
        "phi": round(phi, 6),
        "theta": round(theta, 6),
        "mu": round(mu, 6),
        "half_life_bars": round(half_life, 6),
        "half_life_identity_error": half_life_identity_error,
        "verdict": verdict,
    }


def _simulate_ar1(phi: float, n: int, seed: int) -> List[float]:
    rng = random.Random(seed)
    vals = [0.0]
    for _ in range(n - 1):
        vals.append(phi * vals[-1] + rng.gauss(0.0, 1.0))
    return vals


def export_ou_mean_reversion_manifest(seed: int = 2026) -> Dict[str, Any]:
    """Compare a mean-reverting OU spread against a non-stationary random-walk decoy."""
    mr_series = _simulate_ar1(phi=0.88, n=500, seed=seed)
    rw_decoy = _simulate_ar1(phi=1.00, n=500, seed=seed + 1)

    mr_fit = fit_ou_half_life(mr_series)
    rw_fit = fit_ou_half_life(rw_decoy)

    all_gates_passed = (
        mr_fit["half_life_identity_error"] < 1e-9
        and mr_fit["verdict"] == "TRADE_MEAN_REVERTING"
        and 2.0 <= mr_fit["half_life_bars"] <= 15.0
        and rw_fit["verdict"] != "TRADE_MEAN_REVERTING"
    )

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mean_reverting_spread": mr_fit,
        "random_walk_decoy": rw_fit,
        "gate_summary": {
            "all_gates_passed": all_gates_passed,
            "half_life_identity_error": mr_fit["half_life_identity_error"],
            "decoy_rejected": rw_fit["verdict"] != "TRADE_MEAN_REVERTING",
        },
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OU Mean-Reversion Half-Life Lab.")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    out = export_ou_mean_reversion_manifest()
    print(json.dumps(out, indent=None if args.compact else 2, sort_keys=True))
    return 0 if out["gate_summary"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
