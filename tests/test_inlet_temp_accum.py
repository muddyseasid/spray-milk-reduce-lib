"""Dedicated unit tests for inlet_temp_accum."""

from __future__ import annotations

import math
import unittest

from spray_milk_reduce.atomizer_run_feed import generate_synthetic_spray_samples
from spray_milk_reduce.dairy_snap_wal import DairyRuleVersion
from spray_milk_reduce.inlet_temp_accum import InletTempAccumService
from spray_milk_reduce.powder_humid_norm import PowderHumidNormService
from spray_milk_reduce.tower_ring_reduce import TowerRingReduceService


class TestInletTempAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.rule_v1 = DairyRuleVersion(
            rule_version=1,
            grad_decay=0.9,
            max_grad_norm=1.2,
        )
        self.norm = PowderHumidNormService()
        self.reducer = TowerRingReduceService(rule_version=1)
        raw = generate_synthetic_spray_samples(count=24, include_masked=False, seed=303)
        self.samples = self.norm.normalize_batch("g", raw, self.rule_v1).samples

    def test_micro_batch_accumulation_matches_full_batch_step(self) -> None:
        full_out = self.reducer.reduce_batch(self.samples, self.rule_v1)
        full_svc = InletTempAccumService(rule_version=1, base_lr=0.4)
        full_res = full_svc.apply_full_step(full_out, self.rule_v1)

        micro_svc = InletTempAccumService(rule_version=1, base_lr=0.4)
        for i in range(0, len(self.samples), 6):
            sub_out = self.reducer.reduce_batch(self.samples[i : i + 6], self.rule_v1)
            micro_svc.accumulate_micro_batch(sub_out, self.rule_v1)
        micro_res = micro_svc.finalize_step(self.rule_v1)

        self.assertTrue(micro_res.flushed)
        self.assertEqual(micro_res.last_step.micro_batches_merged, 4)
        for z in ("upper", "middle", "lower"):
            self.assertAlmostEqual(
                full_res.last_step.ring_gradients[z],
                micro_res.last_step.ring_gradients[z],
                places=12,
            )
            self.assertAlmostEqual(
                full_res.last_step.ring_temp_offsets_c[z],
                micro_res.last_step.ring_temp_offsets_c[z],
                places=12,
            )

    def test_l2_norm_clipping_enforces_rule_bound(self) -> None:
        tight_rule = DairyRuleVersion(rule_version=1, max_grad_norm=0.05)
        out = self.reducer.reduce_batch(self.samples, tight_rule)
        svc = InletTempAccumService(rule_version=1, base_lr=0.5)
        rep = svc.apply_full_step(out, tight_rule)
        self.assertTrue(rep.last_step.was_clipped)
        self.assertAlmostEqual(rep.last_step.clipped_grad_norm, 0.05, places=10)

    def test_decay_schedule_scales_effective_lr_per_step(self) -> None:
        out = self.reducer.reduce_batch(self.samples, self.rule_v1)
        svc = InletTempAccumService(rule_version=1, base_lr=0.5)
        r1 = svc.apply_full_step(out, self.rule_v1)
        r2 = svc.apply_full_step(out, self.rule_v1)
        self.assertAlmostEqual(r1.last_step.effective_lr, 0.5, places=12)
        self.assertAlmostEqual(r2.last_step.effective_lr, 0.45, places=12)

    def test_rule_switch_isolates_and_clears_stale_pending_buffers(self) -> None:
        out_v1 = self.reducer.reduce_batch(self.samples[:12], self.rule_v1)
        svc = InletTempAccumService(rule_version=1, base_lr=0.4)
        svc.accumulate_micro_batch(out_v1, self.rule_v1)
        self.assertEqual(svc.get_state().pending_micro_batches, 1)

        rule_v2 = DairyRuleVersion(rule_version=2, grad_decay=0.8)
        isolated = svc.isolate_for_rule_switch(rule_v2)
        self.assertTrue(isolated)
        state = svc.get_state()
        self.assertEqual(state.rule_version, 2)
        self.assertEqual(state.pending_micro_batches, 0)
        self.assertEqual(state.version_isolation_resets, 1)
        self.assertEqual(state.ring_temp_offsets_c, {"upper": 0.0, "middle": 0.0, "lower": 0.0})

    def test_finalize_without_pending_batches_is_noop(self) -> None:
        svc = InletTempAccumService(rule_version=1)
        rep = svc.finalize_step(self.rule_v1)
        self.assertFalse(rep.flushed)
        self.assertIsNone(rep.last_step)

    def test_mismatched_reduction_version_raises(self) -> None:
        out_v1 = self.reducer.reduce_batch(self.samples[:6], self.rule_v1)
        rule_v2 = DairyRuleVersion(rule_version=2)
        svc = InletTempAccumService(rule_version=2)
        with self.assertRaises(ValueError):
            svc.accumulate_micro_batch(out_v1, rule_v2)

    def test_empty_reduction_yields_zero_gradient(self) -> None:
        empty_out = self.reducer.reduce_batch((), self.rule_v1)
        svc = InletTempAccumService(rule_version=1)
        rep = svc.apply_full_step(empty_out, self.rule_v1)
        self.assertTrue(math.isclose(rep.last_step.raw_grad_norm, 0.0))


if __name__ == "__main__":
    unittest.main()
