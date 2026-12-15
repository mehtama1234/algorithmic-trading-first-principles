"""Hidden Markov Model (HMM) 2-State Regime-Switching Forward-Backward Lab (v128 Wave).

Pure Python stdlib 2-state Gaussian HMM (Calm vs. Crisis):
- Exact scaled Forward-Backward algorithm computing filtered P(S_t | r_{1:t}) and smoothed P(S_t | r_{1:T})
- Exact probability-simplex conservation at every timestep (< 1e-12)
- Synthetic Calm -> Crisis -> Calm verification: >85% regime detection accuracy and crisis drawdown reduction.
"""

from __future__ import annotations

import math
import random
from typing import Any


def _gauss_pdf(x: float, mu: float, sigma: float) -> float:
    z = (x - mu) / sigma
    return math.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


def run_hmm_two_state_filter(
    returns: list[float],
    *,
    trans_matrix: list[list[float]] | None = None,
    means: tuple[float, float] = (0.0006, -0.0018),
    vols: tuple[float, float] = (0.008, 0.028),
    init_probs: tuple[float, float] = (0.85, 0.15),
) -> dict[str, Any]:
    """Run exact scaled Forward-Backward inference for a 2-state Gaussian HMM."""
    t_len = len(returns)
    if t_len < 10:
        raise ValueError("returns must contain at least 10 observations")
    a_mat = trans_matrix or [[0.97, 0.03], [0.06, 0.94]]
    row_err = max(abs(sum(row) - 1.0) for row in a_mat)
    if row_err > 1e-9:
        raise ValueError("Transition matrix rows must sum to 1.0")

    alpha: list[list[float]] = []
    scales: list[float] = []
    emissions: list[list[float]] = []

    for t, r_t in enumerate(returns):
        em = [
            max(_gauss_pdf(r_t, means[0], vols[0]), 1e-300),
            max(_gauss_pdf(r_t, means[1], vols[1]), 1e-300),
        ]
        emissions.append(em)
        if t == 0:
            raw = [init_probs[0] * em[0], init_probs[1] * em[1]]
        else:
            prev = alpha[-1]
            raw = [
                (prev[0] * a_mat[0][0] + prev[1] * a_mat[1][0]) * em[0],
                (prev[0] * a_mat[0][1] + prev[1] * a_mat[1][1]) * em[1],
            ]
        c_t = raw[0] + raw[1]
        scales.append(c_t)
        alpha.append([raw[0] / c_t, raw[1] / c_t])

    # Backward pass (scaled)
    beta: list[list[float]] = [[1.0, 1.0] for _ in range(t_len)]
    for t in range(t_len - 2, -1, -1):
        em_next = emissions[t + 1]
        b_next = beta[t + 1]
        c_next = scales[t + 1]
        beta[t] = [
            (a_mat[0][0] * em_next[0] * b_next[0] + a_mat[0][1] * em_next[1] * b_next[1]) / c_next,
            (a_mat[1][0] * em_next[0] * b_next[0] + a_mat[1][1] * em_next[1] * b_next[1]) / c_next,
        ]

    smoothed: list[list[float]] = []
    max_filt_err = 0.0
    max_smooth_err = 0.0
    for t in range(t_len):
        max_filt_err = max(max_filt_err, abs((alpha[t][0] + alpha[t][1]) - 1.0))
        g0 = alpha[t][0] * beta[t][0]
        g1 = alpha[t][1] * beta[t][1]
        gs = g0 + g1
        s_vec = [g0 / gs, g1 / gs]
        max_smooth_err = max(max_smooth_err, abs((s_vec[0] + s_vec[1]) - 1.0))
        smoothed.append(s_vec)

    log_likelihood = sum(math.log(max(c, 1e-300)) for c in scales)
    return {
        "schema_version": "algo_labs.hmm_regime_switching.v1",
        "observations": t_len,
        "filtered_crisis_probs": [row[1] for row in alpha],
        "smoothed_crisis_probs": [row[1] for row in smoothed],
        "log_likelihood": round(log_likelihood, 6),
        "max_filtered_simplex_error": max_filt_err,
        "max_smoothed_simplex_error": max_smooth_err,
        "simplex_conserved": max_filt_err < 1e-12 and max_smooth_err < 1e-12,
    }


def _max_drawdown(returns: list[float]) -> float:
    equity = 1.0
    peak = 1.0
    mdd = 0.0
    for r in returns:
        equity *= 1.0 + r
        if equity > peak:
            peak = equity
        dd = (peak - equity) / peak
        if dd > mdd:
            mdd = dd
    return mdd


def export_hmm_regime_switching_manifest(seed: int = 128) -> dict[str, Any]:
    """Generate deterministic Calm -> Crisis -> Calm panel and verify HMM accuracy & drawdown reduction."""
    rng = random.Random(seed)
    true_states: list[int] = [0] * 100 + [1] * 70 + [0] * 100
    returns: list[float] = []
    for st in true_states:
        if st == 0:
            returns.append(rng.gauss(0.0006, 0.008))
        else:
            returns.append(rng.gauss(-0.0022, 0.030))

    res = run_hmm_two_state_filter(returns)
    smoothed = res["smoothed_crisis_probs"]
    filtered = res["filtered_crisis_probs"]

    correct = sum(
        1 for st, p in zip(true_states, smoothed) if (1 if p >= 0.5 else 0) == st
    )
    accuracy = correct / len(true_states)

    # Causal regime-gated strategy uses lagged filtered probability to avoid lookahead
    gated_returns = [
        returns[t] * (0.25 if (t > 0 and filtered[t - 1] >= 0.50) else 1.0)
        for t in range(len(returns))
    ]
    bh_mdd = _max_drawdown(returns)
    gated_mdd = _max_drawdown(gated_returns)

    simplex_ok = bool(res["simplex_conserved"])
    acc_ok = accuracy >= 0.85
    mdd_reduced = gated_mdd < bh_mdd * 0.75
    all_gates = simplex_ok and acc_ok and mdd_reduced

    return {
        "schema_version": "algo_labs.hmm_regime_switching_manifest.v1",
        "seed": seed,
        "smoothed_regime_accuracy": round(accuracy, 4),
        "buy_and_hold_max_drawdown": round(bh_mdd, 4),
        "hmm_gated_max_drawdown": round(gated_mdd, 4),
        "gate_summary": {
            "simplex_conserved": simplex_ok,
            "regime_accuracy_above_85pct": acc_ok,
            "crisis_drawdown_reduced": mdd_reduced,
            "all_gates_passed": all_gates,
        },
    }
