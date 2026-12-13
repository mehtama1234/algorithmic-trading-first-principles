"""Unit tests for the Order-Book Microstructure, VPIN Toxicity & SOR Lab."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from labs.orderbook_vpin_sor_lab import (
    REGIME_CALM,
    REGIME_TOXIC,
    SCHEMA_VERSION,
    SOURCE_REPO,
    VENUE_IEX_SPEEDBUMP,
    VENUE_LIT_PRIMARY,
    VENUE_MIDPOINT_DARK,
    VENUES,
    compute_vpin_series,
    default_venue_specs,
    export_sor_microstructure_manifest,
    run_sor_execution_comparison,
    simulate_multi_venue_orderbook,
    walk_lit_orderbook,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
LAB_SCRIPT = REPO_ROOT / "labs" / "orderbook_vpin_sor_lab.py"


class TestMultiVenueOrderBookSimulator(unittest.TestCase):
    def test_deterministic_reproducibility_and_book_integrity(self) -> None:
        sim_a = simulate_multi_venue_orderbook(seed=2026, n_steps=160)
        sim_b = simulate_multi_venue_orderbook(seed=2026, n_steps=160)
        self.assertEqual(sim_a["steps"], sim_b["steps"])
        self.assertEqual(sim_a["flow_events"], sim_b["flow_events"])

        sim_c = simulate_multi_venue_orderbook(seed=9999, n_steps=160)
        self.assertNotEqual(sim_a["final_mid"], sim_c["final_mid"])

        calm_spreads: list[float] = []
        toxic_spreads: list[float] = []
        calm_dark: list[int] = []
        toxic_dark: list[int] = []

        for snap in sim_a["steps"]:
            self.assertLess(snap.best_bid, snap.mid_price)
            self.assertGreater(snap.best_ask, snap.mid_price)
            # Bids strictly descending, asks strictly ascending
            for i in range(1, len(snap.lit_bids)):
                self.assertLess(snap.lit_bids[i][0], snap.lit_bids[i - 1][0])
                self.assertGreater(snap.lit_asks[i][0], snap.lit_asks[i - 1][0])
            self.assertGreater(snap.dark_midpoint_liquidity, 0)
            self.assertGreater(snap.iex_protected_liquidity, 0)
            if snap.regime == REGIME_CALM:
                calm_spreads.append(snap.spread_bps)
                calm_dark.append(snap.dark_midpoint_liquidity)
            elif snap.regime == REGIME_TOXIC:
                toxic_spreads.append(snap.spread_bps)
                toxic_dark.append(snap.dark_midpoint_liquidity)

        self.assertGreater(len(calm_spreads), 0)
        self.assertGreater(len(toxic_spreads), 0)
        # Toxic bursts widen lit spreads and contract midpoint dark liquidity
        self.assertGreater(
            sum(toxic_spreads) / len(toxic_spreads),
            sum(calm_spreads) / len(calm_spreads),
        )
        self.assertLess(
            sum(toxic_dark) / len(toxic_dark),
            sum(calm_dark) / len(calm_dark),
        )

    def test_venue_specs_and_fail_closed_validation(self) -> None:
        specs = default_venue_specs()
        self.assertEqual(set(specs.keys()), set(VENUES))
        self.assertEqual(specs[VENUE_IEX_SPEEDBUMP].speedbump_us, 350)
        self.assertLess(
            specs[VENUE_IEX_SPEEDBUMP].adverse_selection_multiplier,
            specs[VENUE_LIT_PRIMARY].adverse_selection_multiplier,
        )

        with self.assertRaises(ValueError):
            simulate_multi_venue_orderbook(n_steps=10)
        with self.assertRaises(ValueError):
            simulate_multi_venue_orderbook(initial_mid=0.0)
        with self.assertRaises(ValueError):
            simulate_multi_venue_orderbook(tick_size=-0.01)
        with self.assertRaises(ValueError):
            simulate_multi_venue_orderbook(seed=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            simulate_multi_venue_orderbook(toxic_windows=[(50, 40)])


class TestVpinToxicityCalculator(unittest.TestCase):
    def test_vpin_exact_bounds_on_balanced_and_one_sided_flow(self) -> None:
        balanced = [
            {"step": t, "regime": REGIME_CALM, "buy_volume": 5_000.0, "sell_volume": 5_000.0}
            for t in range(40)
        ]
        res_bal = compute_vpin_series(balanced, bucket_volume=10_000.0, window_buckets=5)
        self.assertTrue(res_bal["summary"]["all_bounded_unit_interval"])
        self.assertEqual(res_bal["bucket_count"], 40)
        self.assertAlmostEqual(res_bal["summary"]["max_vpin"], 0.0, places=9)
        self.assertAlmostEqual(res_bal["summary"]["min_vpin"], 0.0, places=9)

        one_sided = [
            {"step": t, "regime": REGIME_TOXIC, "buy_volume": 10_000.0, "sell_volume": 0.0}
            for t in range(30)
        ]
        res_one = compute_vpin_series(one_sided, bucket_volume=10_000.0, window_buckets=5)
        self.assertTrue(res_one["summary"]["all_bounded_unit_interval"])
        self.assertAlmostEqual(res_one["summary"]["max_vpin"], 1.0, places=9)
        self.assertAlmostEqual(res_one["summary"]["mean_vpin"], 1.0, places=9)

    def test_vpin_detects_toxic_burst_and_conserves_volume(self) -> None:
        sim = simulate_multi_venue_orderbook(seed=2026, n_steps=240)
        vpin = compute_vpin_series(sim["flow_events"], bucket_volume=20_000.0, window_buckets=8)
        summary = vpin["summary"]

        self.assertTrue(summary["all_bounded_unit_interval"])
        self.assertTrue(summary["toxicity_spike_detected"])
        self.assertGreater(summary["max_vpin_toxic"], summary["max_vpin_calm"])
        self.assertGreater(summary["mean_vpin_toxic"], summary["mean_vpin_calm"])
        self.assertGreaterEqual(summary["min_vpin"], 0.0)
        self.assertLessEqual(summary["max_vpin"], 1.0)

        # Exact volume conservation across full buckets + residual
        reconstructed_vol = vpin["bucket_count"] * vpin["bucket_volume"] + vpin["residual_bucket_volume"]
        self.assertAlmostEqual(reconstructed_vol, vpin["total_input_volume"], places=2)

    def test_vpin_is_strictly_causal(self) -> None:
        sim = simulate_multi_venue_orderbook(seed=2026, n_steps=120)
        orig = compute_vpin_series(sim["flow_events"], bucket_volume=15_000.0, window_buckets=6)

        perturbed_events = [dict(ev) for ev in sim["flow_events"]]
        cutoff = 60
        for ev in perturbed_events[cutoff:]:
            ev["buy_volume"] = 25_000.0
            ev["sell_volume"] = 0.0
        pert = compute_vpin_series(perturbed_events, bucket_volume=15_000.0, window_buckets=6)

        self.assertEqual(orig["step_vpin"][:cutoff], pert["step_vpin"][:cutoff])

    def test_vpin_fail_closed_validation(self) -> None:
        with self.assertRaises(ValueError):
            compute_vpin_series([], bucket_volume=10_000.0)
        with self.assertRaises(ValueError):
            compute_vpin_series([{"buy_volume": -1.0, "sell_volume": 100.0}], bucket_volume=100.0)
        with self.assertRaises(ValueError):
            compute_vpin_series([{"buy_volume": float("nan"), "sell_volume": 100.0}], bucket_volume=100.0)
        with self.assertRaises(ValueError):
            compute_vpin_series([{"buy_volume": 100.0, "sell_volume": 100.0}], bucket_volume=0.0)
        with self.assertRaises(ValueError):
            compute_vpin_series([{"buy_volume": 100.0, "sell_volume": 100.0}], window_buckets=0)


class TestSmartOrderRouterComparison(unittest.TestCase):
    def test_walk_lit_orderbook_exact_vwap_and_overflow(self) -> None:
        asks = ((100.01, 500), (100.02, 500))
        filled, vwap, lvls = walk_lit_orderbook(asks, 750, side="BUY", tick_size=0.01)
        self.assertEqual(filled, 750)
        self.assertEqual(lvls, 2)
        expected_vwap = (500 * 100.01 + 250 * 100.02) / 750
        self.assertAlmostEqual(vwap, expected_vwap, places=9)

        # Overflow beyond visible book walks deeper at worse prices
        filled_ov, vwap_ov, lvls_ov = walk_lit_orderbook(
            asks, 3_000, side="BUY", tick_size=0.01, overflow_tranche=1_000
        )
        self.assertEqual(filled_ov, 3_000)
        self.assertEqual(lvls_ov, 4)
        self.assertGreater(vwap_ov, 100.02)

    def test_sor_conservation_and_shortfall_savings_across_seeds_and_sides(self) -> None:
        for seed in (2026, 77, 1337):
            for side in ("BUY", "SELL"):
                res = run_sor_execution_comparison(
                    seed=seed,
                    n_steps=240,
                    target_shares=100_000,
                    side=side,
                )
                gates = res["gate_summary"]
                self.assertTrue(gates["vpin_bounded_0_1_passed"], f"seed={seed} side={side}")
                self.assertTrue(gates["vpin_detects_toxic_burst_passed"], f"seed={seed} side={side}")
                self.assertTrue(gates["share_conservation_passed"], f"seed={seed} side={side}")
                self.assertTrue(gates["sor_beats_naive_is_passed"], f"seed={seed} side={side}")
                self.assertTrue(gates["sor_beats_twap_is_passed"], f"seed={seed} side={side}")
                self.assertTrue(gates["sor_throttles_lit_in_toxic_passed"], f"seed={seed} side={side}")
                self.assertTrue(gates["all_gates_passed"], f"seed={seed} side={side}")

                comp = res["comparison"]
                self.assertLess(comp["sor_is_bps"], comp["naive_is_bps"])
                self.assertLess(comp["sor_is_bps"], comp["twap_is_bps"])
                self.assertGreater(comp["is_savings_vs_naive_bps"], 0.0)
                self.assertGreater(comp["notional_savings_vs_naive_usd"], 0.0)

                for sname, sdata in res["strategies"].items():
                    self.assertEqual(
                        sum(sdata["venue_fills"].values()),
                        100_000,
                        f"{sname} share conservation failed",
                    )

                sor_fills = res["strategies"]["vpin_adaptive_sor"]["venue_fills"]
                self.assertGreater(sor_fills[VENUE_MIDPOINT_DARK], 0)
                self.assertGreater(sor_fills[VENUE_IEX_SPEEDBUMP], 0)

    def test_non_divisible_prime_share_count_conservation(self) -> None:
        prime_shares = 37_123
        res = run_sor_execution_comparison(seed=2026, n_steps=180, target_shares=prime_shares)
        for sdata in res["strategies"].values():
            self.assertEqual(sum(sdata["venue_fills"].values()), prime_shares)
            self.assertEqual(sdata["total_filled_shares"], prime_shares)
            self.assertTrue(sdata["share_conservation_exact"])

    def test_sor_fail_closed_validation(self) -> None:
        with self.assertRaises(ValueError):
            run_sor_execution_comparison(side="HOLD")
        with self.assertRaises(ValueError):
            run_sor_execution_comparison(target_shares=50)
        with self.assertRaises(ValueError):
            run_sor_execution_comparison(vpin_elevated_threshold=0.70, vpin_toxic_threshold=0.50)


class TestCanonicalManifestAndCli(unittest.TestCase):
    def test_manifest_schema_and_json_roundtrip(self) -> None:
        manifest = export_sor_microstructure_manifest()
        self.assertEqual(manifest["schema_version"], SCHEMA_VERSION)
        self.assertEqual(manifest["source_repo"], SOURCE_REPO)
        self.assertTrue(manifest["gate_summary"]["all_gates_passed"])

        encoded = json.dumps(manifest, sort_keys=True)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["schema_version"], "sor_microstructure_manifest.v1")
        self.assertEqual(
            set(decoded["venues"].keys()),
            {VENUE_LIT_PRIMARY, VENUE_MIDPOINT_DARK, VENUE_IEX_SPEEDBUMP},
        )

    def test_cli_compact_and_output_file(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(LAB_SCRIPT), "--compact"],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 1)
        payload = json.loads(lines[0])
        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
        self.assertTrue(payload["gate_summary"]["all_gates_passed"])

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "sor_manifest.json"
            subprocess.run(
                [
                    sys.executable,
                    str(LAB_SCRIPT),
                    "--seed",
                    "2026",
                    "--target-shares",
                    "50000",
                    "--compact",
                    "--output",
                    str(out_file),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            written = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(written["config"]["target_shares"], 50_000)
            self.assertTrue(written["gate_summary"]["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
