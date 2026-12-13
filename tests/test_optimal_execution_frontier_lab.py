"""Unit tests for labs/optimal_execution_frontier_lab.py."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from labs.optimal_execution_frontier_lab import export_execution_frontier_manifest


class TestOptimalExecutionFrontierLab(unittest.TestCase):
    def test_pareto_frontier_monotonicity_and_conservation(self) -> None:
        m = export_execution_frontier_manifest()
        self.assertEqual(m["schema_version"], "execution_frontier_manifest.v1")
        self.assertTrue(m["gate_summary"]["all_gates_passed"])
        self.assertTrue(m["gate_summary"]["cost_monotone_increasing"])
        self.assertTrue(m["gate_summary"]["risk_monotone_decreasing"])
        self.assertLess(m["gate_summary"]["max_share_conservation_error"], 1e-9)

    def test_deterministic_and_cli_compact(self) -> None:
        m1 = export_execution_frontier_manifest()
        m2 = export_execution_frontier_manifest()
        self.assertEqual(m1["manifest_sha256"], m2["manifest_sha256"])

        proc = subprocess.run(
            [sys.executable, str(ROOT / "labs" / "optimal_execution_frontier_lab.py"), "--compact"],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout)
        self.assertTrue(parsed["gate_summary"]["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
