"""Unit tests for labs/vol_managed_factor_lab.py."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from labs.vol_managed_factor_lab import export_vol_managed_factor_manifest


class TestVolManagedFactorLab(unittest.TestCase):
    def test_manifest_gates_and_crash_protection(self) -> None:
        manifest = export_vol_managed_factor_manifest(seed=2026)
        self.assertEqual(manifest["schema_version"], "vol_managed_factor_manifest.v1")
        self.assertTrue(manifest["gate_summary"]["all_gates_passed"])

        strat = manifest["strategies"]
        mm_mom = strat["moreira_muir_momentum"]["oos_metrics"]
        un_mom = strat["unmanaged_momentum"]["oos_metrics"]
        vm_mf = strat["vol_managed_multifactor"]["oos_metrics"]
        un_mf = strat["unmanaged_multifactor"]["oos_metrics"]

        # Vol-managed strategies strictly beat unmanaged on Sharpe, Calmar, and Max Drawdown
        self.assertGreater(mm_mom["sharpe_ratio"], un_mom["sharpe_ratio"])
        self.assertGreater(mm_mom["calmar_ratio"], un_mom["calmar_ratio"])
        self.assertLess(mm_mom["max_drawdown"], un_mom["max_drawdown"])

        self.assertGreater(vm_mf["sharpe_ratio"], un_mf["sharpe_ratio"])
        self.assertGreater(vm_mf["calmar_ratio"], un_mf["calmar_ratio"])
        self.assertLess(vm_mf["max_drawdown"], un_mf["max_drawdown"])

        # Exact net-of-cost return conservation (< 1e-9)
        for name, entry in strat.items():
            self.assertTrue(entry["conservation_exact"], msg=name)
            self.assertLess(entry["oos_metrics"]["conservation_max_abs_error"], 1e-9)

    def test_deterministic_and_cli_compact(self) -> None:
        m1 = export_vol_managed_factor_manifest(seed=2026)
        m2 = export_vol_managed_factor_manifest(seed=2026)
        self.assertEqual(json.dumps(m1, sort_keys=True), json.dumps(m2, sort_keys=True))

        proc = subprocess.run(
            [sys.executable, str(ROOT / "labs" / "vol_managed_factor_lab.py"), "--compact"],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["schema_version"], "vol_managed_factor_manifest.v1")
        self.assertTrue(parsed["gate_summary"]["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
