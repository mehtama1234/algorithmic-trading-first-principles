"""Unit tests for labs/dispersion_correlation_lab.py."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from labs.dispersion_correlation_lab import export_dispersion_correlation_manifest


class TestDispersionCorrelationLab(unittest.TestCase):
    def test_variance_conservation_and_corr_risk_premium(self) -> None:
        m = export_dispersion_correlation_manifest()
        self.assertEqual(m["schema_version"], "dispersion_correlation_manifest.v1")
        self.assertTrue(m["gate_summary"]["all_gates_passed"])
        self.assertLess(m["gate_summary"]["max_variance_conservation_error"], 1e-9)
        self.assertLess(m["gate_summary"]["max_corr_recovery_error"], 1e-9)
        self.assertGreater(m["correlation_risk_premium"], 0.15)
        self.assertGreater(m["crisis_spike"]["index_vol"], m["realized_calm"]["index_vol"])

    def test_deterministic_and_cli_compact(self) -> None:
        m1 = export_dispersion_correlation_manifest()
        m2 = export_dispersion_correlation_manifest()
        self.assertEqual(m1["manifest_sha256"], m2["manifest_sha256"])

        proc = subprocess.run(
            [sys.executable, str(ROOT / "labs" / "dispersion_correlation_lab.py"), "--compact"],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout)
        self.assertTrue(parsed["gate_summary"]["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
