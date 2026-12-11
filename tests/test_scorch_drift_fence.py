"""Dedicated unit tests for scorch_drift_fence."""

from __future__ import annotations

import math
import unittest

from spray_milk_reduce.atomizer_run_feed import SpraySample
from spray_milk_reduce.dairy_snap_wal import DairyRuleVersion
from spray_milk_reduce.powder_humid_norm import PowderHumidNormService
from spray_milk_reduce.scorch_drift_fence import ScorchDriftFenceService
from spray_milk_reduce.tower_ring_reduce import TowerRingReduceService


class TestScorchDriftFence(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ScorchDriftFenceService()
        self.rule = DairyRuleVersion(rule_version=1, scorch_threshold=0.55)
        self.norm = PowderHumidNormService()
        self.reducer = TowerRingReduceService(rule_version=1)

    def test_extreme_positive_logits_never_overflow(self) -> None:
        weights = self.svc.compute_stable_weights(
            {"upper": 10_000.0, "middle": 9_999.0, "lower": 9_998.0}
        )
        self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in weights.values()))
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=12)
        self.assertGreater(weights["upper"], weights["middle"])

    def test_extreme_negative_logits_never_underflow_to_nan(self) -> None:
        weights = self.svc.compute_stable_weights(
            {"upper": -10_000.0, "middle": -10_001.0, "lower": -10_002.0}
        )
        self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in weights.values()))
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=12)

    def test_shift_invariance_holds_for_constant_offset(self) -> None:
        base = self.svc.compute_stable_weights({"upper": 2.5, "middle": 1.0, "lower": -0.5})
        shifted = self.svc.compute_stable_weights(
            {"upper": 5002.5, "middle": 5001.0, "lower": 4999.5}
        )
        for z in ("upper", "middle", "lower"):
            self.assertAlmostEqual(base[z], shifted[z], places=12)

    def test_outlier_ring_triggers_quarantine_action(self) -> None:
        samples = [
            SpraySample("U1", "NZ-01", "upper", 1000, 3.2, 1e9 + 520.0, 86.0, 1.0),
            SpraySample("M1", "NZ-02", "middle", 1001, 3.2, 1e9 + 520.0, 86.0, 1.1),
            SpraySample("L1", "NZ-03", "lower", 1002, 3.8, 1e9 + 525.0, 96.0, 9.5),
        ]
        normed = self.norm.normalize_batch("scorch", samples, self.rule)
        reduced = self.reducer.reduce_batch(normed.samples, self.rule)
        report = self.svc.evaluate_reduction(reduced, self.rule)
        self.assertEqual([a.ring_zone for a in report.quarantined_actions], ["lower"])
        self.assertTrue(report.ring_scores["lower"].quarantined)
        self.assertAlmostEqual(report.weight_sum, 1.0, places=12)

    def test_rule_scorch_threshold_controls_quarantine_sensitivity(self) -> None:
        samples = [
            SpraySample("U1", "NZ-01", "upper", 1000, 3.2, 1e9 + 520.0, 86.0, 1.0),
            SpraySample("M1", "NZ-02", "middle", 1001, 3.2, 1e9 + 520.0, 86.0, 1.0),
            SpraySample("L1", "NZ-03", "lower", 1002, 3.3, 1e9 + 520.0, 88.0, 2.2),
        ]
        normed = self.norm.normalize_batch("thr", samples, self.rule)
        reduced = self.reducer.reduce_batch(normed.samples, self.rule)
        strict_rule = DairyRuleVersion(rule_version=1, scorch_threshold=0.45)
        relaxed_rule = DairyRuleVersion(rule_version=1, scorch_threshold=0.95)
        r_strict = self.svc.evaluate_reduction(reduced, strict_rule)
        r_relaxed = self.svc.evaluate_reduction(reduced, relaxed_rule)
        self.assertEqual(len(r_strict.quarantined_actions), 1)
        self.assertEqual(len(r_relaxed.quarantined_actions), 0)

    def test_bounded_ratio_guards_zero_and_nan(self) -> None:
        self.assertEqual(self.svc.compute_bounded_ratio(0.0, 0.0), 0.0)
        self.assertEqual(self.svc.compute_bounded_ratio(5.0, 0.0, cap=100.0), 100.0)
        self.assertEqual(self.svc.compute_bounded_ratio(-5.0, 0.0, cap=100.0), -100.0)
        self.assertEqual(self.svc.compute_bounded_ratio(math.nan, 2.0), 0.0)

    def test_empty_reduction_and_empty_logits_handled_cleanly(self) -> None:
        self.assertEqual(self.svc.compute_stable_weights({}), {})
        empty_red = self.reducer.reduce_batch((), self.rule)
        rep = self.svc.evaluate_reduction(empty_red, self.rule)
        self.assertEqual(rep.quarantined_actions, ())
        self.assertEqual(rep.weight_sum, 0.0)


if __name__ == "__main__":
    unittest.main()
