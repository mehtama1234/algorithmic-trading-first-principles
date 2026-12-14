"""Unit tests for Hierarchical Risk Parity (HRP) Covariance Clustering Lab."""

from __future__ import annotations

import unittest

from labs.hrp_covariance_clustering_lab import (
    export_hrp_covariance_clustering_manifest,
)


class TestHrpCovarianceClusteringLab(unittest.TestCase):
    def test_manifest_gates_and_variance_reduction(self) -> None:
        m = export_hrp_covariance_clustering_manifest()
        self.assertTrue(m["gate_summary"]["all_gates_passed"])
        self.assertLess(m["gate_summary"]["simplex_conservation_error"], 1e-9)
        self.assertTrue(m["gate_summary"]["hrp_beats_equal_weight_variance"])
        self.assertGreater(m["variance_reduction_pct"], 0.25)


if __name__ == "__main__":
    unittest.main()
