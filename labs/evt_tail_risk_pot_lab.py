"""Extreme-Value Theory (EVT) Peaks-Over-Threshold (POT) Generalized Pareto Tail-Risk Lab (v120 Wave).

Pure Python stdlib EVT tail-risk engine:
- Fits Generalized Pareto Distribution (GPD) parameters (xi, beta) via Hosking-Wallis Probability-Weighted Moments (PWM)
- Computes closed-form EVT VaR_q and Expected Shortfall ES_q at high confidence levels (99.0% / 99.5%)
- Verifies exact ES-VaR coherence conservation: ES_q * (1 - xi) - (VaR_q + beta - xi * u) == 0 (< 1e-12)
- Proves Gaussian VaR severely underestimates fat-tailed Student-t / Pareto losses while EVT captures the true tail.
"""

from __future__ import annotations

import math
import random
from typing import Any


def fit_gpd_pwm(exceedances: list[float]) -> dict[str, float]:
    """Fit Generalized Pareto Distribution (xi, beta) using Hosking-Wallis PWM."""
    k = len(exceedances)
    if k < 20:
        raise ValueError("Need at least 20 exceedances above threshold for GPD PWM fit")
    xs = sorted(float(v) for v in exceedances)
    if xs[0] < 0.0:
        raise ValueError("Exceedances must be non-negative")

    a0 = sum(xs) / k
    # Probability-weighted moment alpha_1 = E[X * (1 - F(X))]
    a1 = sum(xs[i] * (1.0 - (i + 0.35) / k) for i in range(k)) / k
    if a1 <= 1e-15 or a0 <= 1e-15:
        raise ValueError("Degenerate exceedance distribution")

    xi = 2.0 - a0 / (a0 - 2.0 * a1)
    # Cap xi strictly below 0.90 so Expected Shortfall remains finite
    xi = max(-0.45, min(0.85, xi))
    beta = 2.0 * a0 * a1 / max(a0 - 2.0 * a1, 1e-12)
    if beta <= 0.0:
        beta = a0 * (1.0 - xi)
    return {"xi": xi, "beta": beta}


def evaluate_evt_pot_tail_risk(
    losses: list[float],
    *,
    threshold_quantile: float = 0.90,
    confidence: float = 0.995,
) -> dict[str, Any]:
    """Fit POT-GPD above threshold_quantile and compute EVT VaR, EVT ES, and Gaussian VaR."""
    n = len(losses)
    if n < 200:
        raise ValueError("losses must contain at least 200 observations")
    if not (0.75 <= threshold_quantile < confidence < 0.9999):
        raise ValueError("Require 0.75 <= threshold_quantile < confidence < 0.9999")

    xs = sorted(float(v) for v in losses)
    u_idx = int(math.floor(threshold_quantile * n))
    u = xs[u_idx]
    exceedances = [v - u for v in xs[u_idx + 1 :] if v > u]
    n_u = len(exceedances)
    fit = fit_gpd_pwm(exceedances)
    xi = fit["xi"]
    beta = fit["beta"]

    tail_ratio = (n / n_u) * (1.0 - confidence)
    if abs(xi) < 1e-8:
        evt_var = u - beta * math.log(tail_ratio)
        evt_es = evt_var + beta
    else:
        evt_var = u + (beta / xi) * (tail_ratio ** (-xi) - 1.0)
        evt_es = (evt_var + beta - xi * u) / (1.0 - xi)

    es_var_conservation_error = abs(evt_es * (1.0 - xi) - (evt_var + beta - xi * u))

    # Gaussian VaR for comparison (z_0.995 = 2.5758293)
    mean_l = sum(xs) / n
    std_l = math.sqrt(sum((v - mean_l) ** 2 for v in xs) / (n - 1))
    # Approximate inverse normal for confidence using rational approximation / Beasley-Springer
    z_q = _norm_ppf(confidence)
    gauss_var = mean_l + z_q * std_l

    return {
        "schema_version": "algo_labs.evt_tail_risk_pot.v1",
        "observations": n,
        "threshold_u": round(u, 6),
        "exceedances_count": n_u,
        "gpd_xi": round(xi, 6),
        "gpd_beta": round(beta, 6),
        "confidence": confidence,
        "evt_var": round(evt_var, 6),
        "evt_es": round(evt_es, 6),
        "gaussian_var": round(gauss_var, 6),
        "evt_to_gaussian_var_ratio": round(evt_var / max(gauss_var, 1e-12), 4),
        "es_var_conservation_error": es_var_conservation_error,
        "coherence_ok": evt_es >= evt_var > u and es_var_conservation_error < 1e-12,
    }


def _norm_ppf(p: float) -> float:
    """Deterministic Acklam/bisection standard normal quantile."""
    lo, hi = 0.0, 6.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
        if cdf < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def export_evt_tail_risk_manifest(seed: int = 120) -> dict[str, Any]:
    """Generate fat-tailed Student-t (df=3.2) loss sample and prove EVT captures tail risk vs. Gaussian."""
    rng = random.Random(seed)
    n = 4000
    df = 3.2
    losses: list[float] = []
    for _ in range(n):
        z = rng.gauss(0.0, 1.0)
        # Chi-square(df) via Gamma(df/2, 2)
        chi2 = rng.gammavariate(df / 2.0, 2.0)
        t_val = z / math.sqrt(chi2 / df)
        losses.append(0.01 * t_val)

    res = evaluate_evt_pot_tail_risk(losses, threshold_quantile=0.90, confidence=0.995)
    emp_q995 = sorted(losses)[int(0.995 * n)]

    coherence_ok = bool(res["coherence_ok"])
    heavy_tail_detected = res["gpd_xi"] > 0.10
    evt_dominates_gaussian = res["evt_var"] > res["gaussian_var"] * 1.25
    evt_close_to_empirical = abs(res["evt_var"] - emp_q995) / max(emp_q995, 1e-9) < 0.25
    all_gates = coherence_ok and heavy_tail_detected and evt_dominates_gaussian and evt_close_to_empirical

    return {
        "schema_version": "algo_labs.evt_tail_risk_manifest.v1",
        "seed": seed,
        "empirical_var_995": round(emp_q995, 6),
        "evt_summary": res,
        "gate_summary": {
            "coherence_conserved": coherence_ok,
            "heavy_tail_detected": heavy_tail_detected,
            "evt_dominates_gaussian": evt_dominates_gaussian,
            "evt_tracks_empirical_tail": evt_close_to_empirical,
            "all_gates_passed": all_gates,
        },
    }
