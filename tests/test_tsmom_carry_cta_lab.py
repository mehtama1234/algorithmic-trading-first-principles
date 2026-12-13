"""Unit tests for labs/tsmom_carry_cta_lab.py."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from labs.tsmom_carry_cta_lab import export_tsmom_carry_cta_manifest


class TestTsmomCarryCtaLab(unittest.TestCase):
    def test_cta_crisis_alpha_and_conservation(self) -> None:
        m = export_tsmom_carry_cta_manifest(seed=2026)
        self.assertEqual(m["schema_version"], "tsmom_carry_cta_manifest.v1")
        self.assertTrue(m["gate_summary"]["all_gates_passed"])
        self.assertTrue(m["crisis_alpha"]["crisis_alpha_positive"])
        self.assertGreater(m["crisis_alpha"]["equity_bear_cta_return"], 0.0)
        self.assertLess(m["crisis_alpha"]["equity_bear_benchmark_return"], 0.0)
        self.assertLess(m["strategies"]["tsmom_carry_cta"]["conservation_max_abs_error"], 1e-9)

    def test_deterministic_and_cli_compact(self) -> None:
        m1 = export_tsmom_carry_cta_manifest(seed=2026)
        m2 = export_tsmom_carry_cta_manifest(seed=2026)
        self.assertEqual(m1["manifest_sha256"], m2["manifest_sha256"])

        proc = subprocess.run(
            [sys.executable, str(ROOT / "labs" / "tsmom_carry_cta_lab.py"), "--compact"],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout)
        self.assertTrue(parsed["gate_summary"]["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
