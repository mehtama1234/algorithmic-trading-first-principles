"""Hard-gate unit tests for labs/portfolio_optimization_impact_lab.py.

Verifies:
1. Symmetric Jacobi eigendecomposition, PSD covariance checks, and eigenvalue-clipping repair.
2. Hierarchical Risk Parity (HRP) simplex conservation, clustering, and OOS variance
   improvement over naive Markowitz under noisy finite-sample covariances.
3. Black-Litterman zero-view collapse, directional view tilts, confidence-monotonic
   uncertainty bands, and simplex weight conservation.
4. Almgren-Chriss optimal execution slicing (TWAP, VWAP, IS): exact quantity
   conservation, IS utility dominance, and risk-cost frontier monotonicity in urgency.
5. Strategy capacity ceilings (alpha budget, breakeven, ADV cap) and hard cap enforcement.
6. Investing OS export contract, byte-for-byte determinism, and CLI round-trip.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from labs.portfolio_optimization_impact_lab import (
    DEFAULT_ASSETS,
    DEFAULT_CLUSTERS,
    DEFAULT_MARKET_WEIGHTS,
    DEFAULT_VOLS,
    SCHEMA_VERSION,
    SOURCE_REPO,
    AlmgrenChrissParams,
    BlackLittermanView,
    StrategyCapacitySpec,
    build_clustered_true_covariance,
    compare_execution_schedules,
    compute_almgren_chriss_is_schedule,
    compute_black_litterman_allocation,
    compute_hrp_allocation,
    compute_naive_markowitz_weights,
    compute_strategy_capacity_ceiling,
    compute_twap_schedule,
    compute_vwap_schedule,
    enforce_capacity_ceiling,
    ensure_psd_covariance,
    estimate_annual_impact_drag_bps,
    evaluate_hrp_vs_markowitz_oos,
    export_portfolio_optimization_for_investing_os,
    is_psd_covariance,
    jacobi_eigendecomposition,
    project_to_simplex,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPSDCovarianceHygiene(unittest.TestCase):
    def test_jacobi_eigendecomposition_accuracy_and_orthogonality(self) -> None:
        matrix = [
            [4.0, 1.2, -0.5, 0.3],
            [1.2, 3.0, 0.8, -0.2],
            [-0.5, 0.8, 2.5, 0.4],
            [0.3, -0.2, 0.4, 1.8],
        ]
        eigs, vecs = jacobi_eigendecomposition(matrix)
        n = len(matrix)
        # Eigenvalues sorted descending
        self.assertEqual(eigs, sorted(eigs, reverse=True))
        # Check A v_k == lambda_k v_k and V^T V == I
        for k in range(n):
            vk = [vecs[r][k] for r in range(n)]
            av = [sum(matrix[r][c] * vk[c] for c in range(n)) for r in range(n)]
            for r in range(n):
                self.assertAlmostEqual(av[r], eigs[k] * vk[r], places=9)
            for j in range(n):
                vj = [vecs[r][j] for r in range(n)]
                dot = sum(vk[r] * vj[r] for r in range(n))
                self.assertAlmostEqual(dot, 1.0 if k == j else 0.0, places=9)

    def test_psd_check_rejects_non_psd_and_asymmetric_and_repairs(self) -> None:
        # Impossible correlation matrix: (0,1)=0.95, (0,2)=0.95, (1,2)=-0.95
        non_psd = [
            [1.00, 0.95, 0.95],
            [0.95, 1.00, -0.95],
            [0.95, -0.95, 1.00],
        ]
        ok_before, min_eig_before = is_psd_covariance(non_psd)
        self.assertFalse(ok_before)
        self.assertLess(min_eig_before, -0.5)

        repaired, diag = ensure_psd_covariance(non_psd, min_eigenvalue=1e-6)
        ok_after, min_eig_after = is_psd_covariance(repaired)
        self.assertTrue(ok_after)
        self.assertGreaterEqual(min_eig_after, 1e-6 - 1e-10)
        self.assertFalse(diag["was_psd"])
        self.assertTrue(diag["is_psd_after"])
        self.assertGreaterEqual(diag["clipped_eigenvalue_count"], 1)
        self.assertGreater(diag["frobenius_adjustment"], 0.0)

        # Asymmetric matrix fails symmetry check
        asym = [[1.0, 0.5], [0.1, 1.0]]
        asym_ok, _ = is_psd_covariance(asym)
        self.assertFalse(asym_ok)

    def test_simplex_projection_exact_conservation(self) -> None:
        for raw in ([-0.5, 1.8, -0.3, 0.2], [0.0, 0.0, 0.0], [10.0, 20.0, 30.0]):
            proj = project_to_simplex(raw)
            self.assertAlmostEqual(sum(proj), 1.0, places=12)
            self.assertTrue(all(w >= 0.0 for w in proj))


class TestHierarchicalRiskParity(unittest.TestCase):
    def test_hrp_simplex_conservation_and_inverse_vol_ordering(self) -> None:
        names = ["LOW_VOL", "MID_VOL", "HIGH_VOL"]
        diag_cov = [
            [0.05 ** 2, 0.0, 0.0],
            [0.0, 0.15 ** 2, 0.0],
            [0.0, 0.0, 0.30 ** 2],
        ]
        for linkage in ("single", "complete", "average"):
            res = compute_hrp_allocation(names, diag_cov, linkage=linkage)
            self.assertLess(res["simplex_error"], 1e-9)
            self.assertGreaterEqual(res["min_weight"], 0.0)
            self.assertGreater(res["weights"]["LOW_VOL"], res["weights"]["MID_VOL"])
            self.assertGreater(res["weights"]["MID_VOL"], res["weights"]["HIGH_VOL"])

        # Single-asset edge case
        single = compute_hrp_allocation(["ONLY"], [[0.04]])
        self.assertAlmostEqual(single["weights"]["ONLY"], 1.0, places=12)

    def test_hrp_beats_naive_markowitz_oos_under_noisy_covariances(self) -> None:
        true_cov = build_clustered_true_covariance(
            DEFAULT_VOLS,
            DEFAULT_CLUSTERS,
            within_cluster_corr=0.85,
            between_cluster_corr=0.15,
        )
        for seed in (2026, 2027, 42):
            oos = evaluate_hrp_vs_markowitz_oos(
                DEFAULT_ASSETS,
                true_cov,
                sample_periods=20,
                n_trials=25,
                seed=seed,
            )
            self.assertTrue(oos["hrp_strictly_improves_oos_variance"])
            self.assertLess(
                oos["mean_oos_variance_hrp"],
                oos["mean_oos_variance_markowitz_unconstrained"],
            )
            self.assertGreater(oos["hrp_win_rate_vs_unconstrained"], 0.60)
            self.assertGreater(oos["variance_reduction_vs_unconstrained_pct"], 5.0)

    def test_naive_markowitz_long_only_simplex_conservation(self) -> None:
        true_cov = build_clustered_true_covariance(DEFAULT_VOLS, DEFAULT_CLUSTERS)
        mv_lo = compute_naive_markowitz_weights(DEFAULT_ASSETS, true_cov, long_only=True)
        self.assertLess(mv_lo["simplex_error"], 1e-9)
        self.assertGreaterEqual(mv_lo["min_weight"], 0.0)


class TestBlackLittermanWithUncertaintyBands(unittest.TestCase):
    def setUp(self) -> None:
        self.true_cov = build_clustered_true_covariance(DEFAULT_VOLS, DEFAULT_CLUSTERS)

    def test_zero_views_and_zero_confidence_collapse_to_equilibrium_prior(self) -> None:
        res_empty = compute_black_litterman_allocation(
            DEFAULT_ASSETS,
            self.true_cov,
            DEFAULT_MARKET_WEIGHTS,
            views=[],
        )
        res_zero_conf = compute_black_litterman_allocation(
            DEFAULT_ASSETS,
            self.true_cov,
            DEFAULT_MARKET_WEIGHTS,
            views=[
                BlackLittermanView(
                    name="zero_conf_view",
                    pick_weights={"US_TECH_GROWTH": 1.0},
                    expected_return=0.25,
                    confidence=0.0,
                )
            ],
        )
        for res in (res_empty, res_zero_conf):
            self.assertLess(res["simplex_error"], 1e-9)
            self.assertGreaterEqual(res["min_weight"], 0.0)
            for asset in DEFAULT_ASSETS:
                self.assertAlmostEqual(
                    res["posterior_returns"][asset],
                    res["equilibrium_prior_returns"][asset],
                    places=12,
                )
                self.assertAlmostEqual(
                    res["weights"][asset],
                    res["market_weights"][asset],
                    places=9,
                )

    def test_bullish_view_tilts_posterior_and_confidence_narrows_uncertainty_bands(self) -> None:
        low_conf_view = [
            BlackLittermanView(
                name="bullish_gold_low_conf",
                pick_weights={"GOLD_COMMODITIES": 1.0},
                expected_return=0.12,
                confidence=0.25,
            )
        ]
        high_conf_view = [
            BlackLittermanView(
                name="bullish_gold_high_conf",
                pick_weights={"GOLD_COMMODITIES": 1.0},
                expected_return=0.12,
                confidence=0.85,
            )
        ]
        res_low = compute_black_litterman_allocation(
            DEFAULT_ASSETS, self.true_cov, DEFAULT_MARKET_WEIGHTS, low_conf_view
        )
        res_high = compute_black_litterman_allocation(
            DEFAULT_ASSETS, self.true_cov, DEFAULT_MARKET_WEIGHTS, high_conf_view
        )

        # Bullish view raises posterior return and weight for GOLD_COMMODITIES
        prior_gold = res_low["equilibrium_prior_returns"]["GOLD_COMMODITIES"]
        self.assertGreater(res_low["posterior_returns"]["GOLD_COMMODITIES"], prior_gold)
        self.assertGreater(
            res_high["posterior_returns"]["GOLD_COMMODITIES"],
            res_low["posterior_returns"]["GOLD_COMMODITIES"],
        )
        self.assertGreater(
            res_high["weights"]["GOLD_COMMODITIES"],
            res_high["market_weights"]["GOLD_COMMODITIES"],
        )

        # Higher confidence strictly narrows posterior uncertainty bands
        band_low = res_low["uncertainty_bands"]["GOLD_COMMODITIES"]
        band_high = res_high["uncertainty_bands"]["GOLD_COMMODITIES"]
        self.assertLess(band_high["band_95_width"], band_low["band_95_width"])
        self.assertLess(band_high["posterior_std_error"], band_low["posterior_std_error"])

        # Band ordering holds for all assets
        for band in res_high["uncertainty_bands"].values():
            self.assertLess(band["band_95_lower"], band["band_68_lower"])
            self.assertLess(band["band_68_lower"], band["posterior_return"])
            self.assertLess(band["posterior_return"], band["band_68_upper"])
            self.assertLess(band["band_68_upper"], band["band_95_upper"])

        # Simplex conservation
        self.assertLess(res_low["simplex_error"], 1e-9)
        self.assertLess(res_high["simplex_error"], 1e-9)
        self.assertGreaterEqual(res_low["min_weight"], 0.0)
        self.assertGreaterEqual(res_high["min_weight"], 0.0)

    def test_invalid_view_raises(self) -> None:
        with self.assertRaises(ValueError):
            compute_black_litterman_allocation(
                DEFAULT_ASSETS,
                self.true_cov,
                DEFAULT_MARKET_WEIGHTS,
                [BlackLittermanView("bad", {"NON_EXISTENT": 1.0}, 0.05, 0.5)],
            )
        with self.assertRaises(ValueError):
            BlackLittermanView("bad_conf", {"GOLD_COMMODITIES": 1.0}, 0.05, 1.5)


class TestAlmgrenChrissExecution(unittest.TestCase):
    def test_twap_vwap_is_conservation_dominance_and_urgency_monotonicity(self) -> None:
        params = AlmgrenChrissParams(
            total_quantity=50_000.0,
            arrival_price=100.0,
            adv_quantity=1_000_000.0,
            daily_volatility=0.02,
            horizon_days=1.0,
            n_slices=10,
            permanent_impact_gamma=0.10,
            temporary_impact_eta=0.25,
            fixed_spread_bps=2.5,
            risk_aversion_lambda=1e-6,
        )
        comp = compare_execution_schedules(
            params,
            frontier_lambdas=(0.0, 1e-7, 1e-6, 1e-5, 1e-4),
        )

        # Exact quantity conservation for all schedules
        for name, sched in comp["schedules"].items():
            self.assertLess(sched["quantity_conservation_error"], 1e-9, msg=f"{name} failed conservation")
            self.assertTrue(all(x >= 0.0 for x in sched["slices"]))
            self.assertAlmostEqual(sched["remaining_holdings"][0], params.total_quantity, places=9)
            self.assertAlmostEqual(sched["remaining_holdings"][-1], 0.0, places=9)

        # IS minimizes Almgren-Chriss objective U = E[C] + lambda * V[C]
        self.assertTrue(comp["is_dominates_twap_utility"])
        self.assertTrue(comp["is_dominates_vwap_utility"])

        # VWAP U-shape: open & close slices strictly exceed midday slice
        vwap_slices = comp["schedules"]["VWAP"]["slices"]
        self.assertGreater(vwap_slices[0], vwap_slices[len(vwap_slices) // 2])
        self.assertGreater(vwap_slices[-1], vwap_slices[len(vwap_slices) // 2])

        # Risk-cost frontier monotonicity in urgency lambda
        self.assertTrue(comp["frontier_monotonicity"]["all_monotonic"])
        frontier = comp["risk_cost_frontier"]
        self.assertGreater(frontier[-1]["expected_cost_usd"], frontier[0]["expected_cost_usd"])
        self.assertLess(frontier[-1]["variance_cost_usd2"], frontier[0]["variance_cost_usd2"])
        self.assertGreater(
            frontier[-1]["front_load_ratio_first_slice"],
            frontier[0]["front_load_ratio_first_slice"],
        )

    def test_zero_lambda_is_matches_twap(self) -> None:
        params = AlmgrenChrissParams(
            total_quantity=25_000.0,
            arrival_price=50.0,
            adv_quantity=500_000.0,
            risk_aversion_lambda=0.0,
            n_slices=8,
        )
        twap = compute_twap_schedule(params)
        is_zero = compute_almgren_chriss_is_schedule(params)
        for x_t, x_i in zip(twap["slices"], is_zero["slices"]):
            self.assertAlmostEqual(x_t, x_i, places=10)
        self.assertAlmostEqual(twap["expected_cost_usd"], is_zero["expected_cost_usd"], places=10)

        vwap = compute_vwap_schedule(params)
        self.assertLess(vwap["quantity_conservation_error"], 1e-9)

    def test_extreme_urgency_is_schedule_no_overflow(self) -> None:
        for lam in (10.0, 1e2, 1e4, 1e6, 1e10):
            params = AlmgrenChrissParams(
                total_quantity=50_000.0,
                arrival_price=100.0,
                adv_quantity=1_000_000.0,
                daily_volatility=0.05,
                horizon_days=5.0,
                n_slices=50,
                risk_aversion_lambda=lam,
            )
            sched = compute_almgren_chriss_is_schedule(params)
            self.assertLess(
                sched["quantity_conservation_error"],
                1e-9,
                msg=f"Conservation error too high for lambda={lam}",
            )
            self.assertTrue(all(x >= 0.0 for x in sched["slices"]))
            self.assertAlmostEqual(sched["remaining_holdings"][0], params.total_quantity, places=9)
            self.assertAlmostEqual(sched["remaining_holdings"][-1], 0.0, places=9)
            self.assertGreater(sched["front_load_ratio_first_slice"], 0.99)


class TestStrategyCapacityCeilings(unittest.TestCase):
    def test_capacity_ceilings_and_hard_enforcement(self) -> None:
        spec = StrategyCapacitySpec(
            strategy_name="test_momentum",
            gross_alpha_bps_annual=450.0,
            annual_turnover=5.0,
            portfolio_adv_usd=200_000_000.0,
            daily_volatility=0.015,
            max_adv_participation=0.05,
            target_alpha_capture_floor=0.50,
            rebalance_events_per_year=52.0,
        )
        cap = compute_strategy_capacity_ceiling(spec)
        self.assertGreater(cap["alpha_budget_aum_usd"], 0.0)
        self.assertGreater(cap["breakeven_aum_usd"], cap["alpha_budget_aum_usd"])
        self.assertGreater(cap["adv_cap_aum_usd"], 0.0)
        self.assertEqual(
            cap["max_deployable_aum_usd"],
            min(cap["alpha_budget_aum_usd"], cap["adv_cap_aum_usd"]),
        )

        # Verify exact alpha-budget identity at alpha_budget_aum_usd
        at_alpha = estimate_annual_impact_drag_bps(cap["alpha_budget_aum_usd"], spec)
        self.assertAlmostEqual(
            at_alpha["net_alpha_bps_annual"],
            spec.target_alpha_capture_floor * spec.gross_alpha_bps_annual,
            places=6,
        )

        # Verify exact breakeven identity
        at_be = estimate_annual_impact_drag_bps(cap["breakeven_aum_usd"], spec)
        self.assertAlmostEqual(at_be["net_alpha_bps_annual"], 0.0, places=6)

        # Verify exact ADV cap participation identity
        at_adv = estimate_annual_impact_drag_bps(cap["adv_cap_aum_usd"], spec)
        self.assertAlmostEqual(at_adv["adv_participation_rate"], spec.max_adv_participation, places=9)

        # Enforce capacity: within limit
        ok_req = enforce_capacity_ceiling(cap["max_deployable_aum_usd"] * 0.5, cap)
        self.assertFalse(ok_req["cap_breached"])
        self.assertEqual(ok_req["status"], "WITHIN_CAPACITY")
        self.assertAlmostEqual(ok_req["scale_factor"], 1.0, places=12)

        # Enforce capacity: over limit
        over_req = enforce_capacity_ceiling(cap["max_deployable_aum_usd"] * 2.0, cap)
        self.assertTrue(over_req["cap_breached"])
        self.assertEqual(over_req["status"], "CAPPED_AT_CAPACITY_CEILING")
        self.assertAlmostEqual(over_req["approved_aum_usd"], cap["max_deployable_aum_usd"], places=6)
        self.assertAlmostEqual(over_req["scale_factor"], 0.5, places=9)

        with self.assertRaises(ValueError):
            enforce_capacity_ceiling(-100.0, cap)

    def test_invalid_impact_parameters_raise_value_error(self) -> None:
        base_kwargs = {
            "strategy_name": "invalid_impact",
            "gross_alpha_bps_annual": 300.0,
            "annual_turnover": 2.0,
            "portfolio_adv_usd": 100_000_000.0,
        }
        # Zero combined impact (prevents ZeroDivisionError)
        with self.assertRaises(ValueError):
            StrategyCapacitySpec(
                **base_kwargs,
                permanent_impact_gamma=0.0,
                temporary_impact_eta=0.0,
            )
        # Negative permanent impact
        with self.assertRaises(ValueError):
            StrategyCapacitySpec(**base_kwargs, permanent_impact_gamma=-0.01)
        # Negative temporary impact
        with self.assertRaises(ValueError):
            StrategyCapacitySpec(**base_kwargs, temporary_impact_eta=-0.01)
        # Negative spread
        with self.assertRaises(ValueError):
            StrategyCapacitySpec(**base_kwargs, spread_bps=-1.0)


class TestExportContractDeterminismAndCLI(unittest.TestCase):
    def test_zero_arg_export_contract_and_determinism(self) -> None:
        p1 = export_portfolio_optimization_for_investing_os()
        random.seed(999999)
        _ = [random.random() for _ in range(50)]
        p2 = export_portfolio_optimization_for_investing_os()

        self.assertEqual(json.dumps(p1, sort_keys=True), json.dumps(p2, sort_keys=True))
        self.assertEqual(p1["schema_version"], SCHEMA_VERSION)
        self.assertEqual(p1["source_repo"], SOURCE_REPO)
        self.assertIn("target_entrypoint", p1)
        self.assertIn("hrp_allocation", p1)
        self.assertIn("black_litterman_allocation", p1)
        self.assertIn("execution_schedules", p1)
        self.assertIn("capacity_ceilings", p1)
        self.assertTrue(p1["gate_summary"]["all_gates_passed"])

    def test_cli_compact_and_output_roundtrip(self) -> None:
        script_path = REPO_ROOT / "labs" / "portfolio_optimization_impact_lab.py"
        proc = subprocess.run(
            [sys.executable, str(script_path), "--compact", "--seed", "2026"],
            cwd=str(REPO_ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        cli_payload = json.loads(proc.stdout)
        self.assertEqual(cli_payload["schema_version"], SCHEMA_VERSION)
        self.assertTrue(cli_payload["gate_summary"]["all_gates_passed"])

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "portfolio_opt_export.json"
            subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "--seed",
                    "2026",
                    "--output",
                    str(out_file),
                ],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            disk_payload = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(
                json.dumps(cli_payload, sort_keys=True),
                json.dumps(disk_payload, sort_keys=True),
            )


if __name__ == "__main__":
    unittest.main()
