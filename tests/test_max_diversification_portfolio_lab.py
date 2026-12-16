"""Unit tests for Maximum Diversification Portfolio (MDP) Frontier Lab."""

from __future__ import annotations

import unittest

from labs.max_diversification_portfolio_lab import export_mdp_frontier_manifest


class TestMaxDiversificationPortfolioLab(unittest.TestCase):
    def test_mdp_dominates_ew_and_mvp_with_exact_conservation(self) -> None:
        m = export_mdp_frontier_manifest()
        gs = m["gate_summary"]
        self.assertTrue(gs["simplex_and_euler_conserved"])
        self.assertTrue(gs["mdp_beats_equal_weight_dr"])
        self.assertTrue(gs["mdp_beats_min_var_dr"])
        self.assertTrue(gs["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
