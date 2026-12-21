"""Glosten-Milgrom (1985) Adverse-Selection Bid-Ask Spread & Bayesian Price-Discovery Lab (v164 wave).

Implements closed-form Glosten-Milgrom sequential-trade market-maker quotes in pure Python stdlib:
    P(Buy) * Ask + P(Sell) * Bid == E[V]   (exact martingale / law-of-iterated-expectations conservation)
    Spread(alpha = 0) == 0.0               (zero adverse-selection collapse)
Verifies exact martingale conservation (< 1e-12) and strict spread monotonicity in informed fraction alpha.
"""

from __future__ import annotations

from typing import Any


def compute_glosten_milgrom_quotes(
    v_low: float = 95.0,
    v_high: float = 105.0,
    prior_high: float = 0.50,
    informed_fraction: float = 0.25,
) -> dict[str, Any]:
    """Compute Glosten-Milgrom Bayesian Ask, Bid, Spread, and Martingale conservation error."""
    if v_high <= v_low:
        raise ValueError("v_high must exceed v_low")
    if not (0.0 < prior_high < 1.0) or not (0.0 <= informed_fraction < 1.0):
        raise ValueError("prior_high in (0, 1) and informed_fraction in [0, 1) required")

    theta = prior_high
    alpha = informed_fraction
    uninformed = 1.0 - alpha
    mu = theta * v_high + (1.0 - theta) * v_low

    # P(Buy | V_H) = alpha + 0.5*(1 - alpha); P(Buy | V_L) = 0.5*(1 - alpha)
    p_buy_given_h = alpha + 0.5 * uninformed
    p_buy_given_l = 0.5 * uninformed
    p_buy = theta * p_buy_given_h + (1.0 - theta) * p_buy_given_l
    p_sell = 1.0 - p_buy

    post_h_given_buy = (theta * p_buy_given_h) / p_buy
    ask = post_h_given_buy * v_high + (1.0 - post_h_given_buy) * v_low

    p_sell_given_h = 0.5 * uninformed
    post_h_given_sell = (theta * p_sell_given_h) / p_sell
    bid = post_h_given_sell * v_high + (1.0 - post_h_given_sell) * v_low

    spread = ask - bid
    martingale_err = abs((p_buy * ask + p_sell * bid) - mu)

    return {
        "prior_mean": mu,
        "p_buy": p_buy,
        "p_sell": p_sell,
        "bid": bid,
        "ask": ask,
        "spread": spread,
        "martingale_conservation_error": martingale_err,
    }


def export_glosten_milgrom_manifest() -> dict[str, Any]:
    """Sweep informed fraction alpha and verify martingale conservation & spread monotonicity."""
    alphas = [0.0, 0.15, 0.35, 0.60]
    runs = [compute_glosten_milgrom_quotes(informed_fraction=a) for a in alphas]

    max_mart_err = max(r["martingale_conservation_error"] for r in runs)
    zero_alpha_spread_err = abs(runs[0]["spread"])
    spreads = [r["spread"] for r in runs]

    mart_ok = max_mart_err < 1e-12
    zero_ok = zero_alpha_spread_err < 1e-12
    spread_monotone = all(spreads[i + 1] > spreads[i] for i in range(len(runs) - 1))
    all_gates = mart_ok and zero_ok and spread_monotone

    return {
        "schema_version": "algo_labs.glosten_milgrom_manifest.v1",
        "spread_ladder": [round(s, 6) for s in spreads],
        "max_martingale_conservation_error": max_mart_err,
        "zero_alpha_spread_error": zero_alpha_spread_err,
        "gate_summary": {
            "martingale_expectation_conserved": mart_ok,
            "zero_adverse_selection_zero_spread": zero_ok,
            "spread_strictly_increasing_with_alpha": spread_monotone,
            "all_gates_passed": all_gates,
        },
    }
