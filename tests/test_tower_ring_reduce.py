"""Dedicated unit tests for tower_ring_reduce."""

from __future__ import annotations

import random
import unittest

from spray_milk_reduce.atomizer_run_feed import generate_synthetic_spray_samples
from spray_milk_reduce.dairy_snap_wal import DairyRuleVersion
from spray_milk_reduce.powder_humid_norm import PowderHumidNormService
from spray_milk_reduce.tower_ring_reduce import TowerRingReduceService


class TestTowerRingReduce(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = DairyRuleVersion(rule_version=1)
        self.norm = PowderHumidNormService()
        raw = generate_synthetic_spray_samples(
            count=36,
            enthalpy_offset=1_000_000_000.0,
            include_masked=False,
            seed=9911,
        )
        self.samples = self.norm.normalize_batch("base", raw, self.rule).samples

    def test_single_vs_full_batch_exact_parity(self) -> None:
        reducer = TowerRingReduceService(rule_version=1)
        full = reducer.reduce_batch(self.samples, self.rule)

        stream = TowerRingReduceService(rule_version=1)
        for idx, s in enumerate(self.samples):
            stream.apply_streaming_shard(f"s-{idx}", (s,), self.rule)
        single = stream.current_output()

        for z in ("upper", "middle", "lower"):
            self.assertAlmostEqual(
                full.ring_summaries[z].moisture_mean,
                single.ring_summaries[z].moisture_mean,
                places=12,
            )
            self.assertAlmostEqual(
                full.ring_summaries[z].moisture_var,
                single.ring_summaries[z].moisture_var,
                places=12,
            )

    def test_micro_batch_and_shuffled_order_parity(self) -> None:
        reducer = TowerRingReduceService(rule_version=1)
        full = reducer.reduce_batch(self.samples, self.rule)

        micro_outs = [
            reducer.reduce_batch(self.samples[i : i + 5], self.rule)
            for i in range(0, len(self.samples), 5)
        ]
        micro = reducer.merge_outputs(micro_outs, self.rule)

        shuffled = list(self.samples)
        random.Random(2026).shuffle(shuffled)
        shuf_out = reducer.reduce_batch(shuffled, self.rule)

        for z in ("upper", "middle", "lower"):
            self.assertAlmostEqual(
                full.ring_summaries[z].norm_moisture_mean,
                micro.ring_summaries[z].norm_moisture_mean,
                places=12,
            )
            self.assertAlmostEqual(
                full.ring_summaries[z].norm_moisture_var,
                shuf_out.ring_summaries[z].norm_moisture_var,
                places=12,
            )

    def test_multi_shard_ring_partition_merge_parity(self) -> None:
        reducer = TowerRingReduceService(rule_version=1)
        full = reducer.reduce_batch(self.samples, self.rule)

        by_nozzle: dict[str, list] = {}
        for s in self.samples:
            by_nozzle.setdefault(s.nozzle_id, []).append(s)
        shard_outs = [reducer.reduce_batch(v, self.rule) for v in by_nozzle.values()]
        merged = reducer.merge_outputs(shard_outs, self.rule)

        for z in ("upper", "middle", "lower"):
            self.assertEqual(full.ring_summaries[z].count, merged.ring_summaries[z].count)
            self.assertAlmostEqual(
                full.ring_summaries[z].enthalpy_mean,
                merged.ring_summaries[z].enthalpy_mean,
                places=10,
            )

    def test_late_shard_retraction_restores_exact_prior_state(self) -> None:
        reducer = TowerRingReduceService(rule_version=1)
        first_half = self.samples[:18]
        late_shard = self.samples[18:]

        before = reducer.apply_streaming_shard("b1", first_half, self.rule)
        reducer.apply_streaming_shard("b2-late", late_shard, self.rule)
        retracted = reducer.retract_shard("b2-late", late_shard, self.rule)

        self.assertEqual(retracted.retracted_count, len(late_shard))
        for z in ("upper", "middle", "lower"):
            self.assertEqual(
                before.ring_summaries[z].count,
                retracted.updated_output.ring_summaries[z].count,
            )
            self.assertAlmostEqual(
                before.ring_summaries[z].moisture_mean,
                retracted.updated_output.ring_summaries[z].moisture_mean,
                places=12,
            )
            self.assertAlmostEqual(
                before.ring_summaries[z].moisture_var,
                retracted.updated_output.ring_summaries[z].moisture_var,
                places=12,
            )

    def test_rule_version_switch_resets_streaming_state(self) -> None:
        reducer = TowerRingReduceService(rule_version=1)
        reducer.apply_streaming_shard("b1", self.samples[:12], self.rule)
        self.assertEqual(reducer.current_output().total_valid_count, 12)

        rule_v2 = DairyRuleVersion(rule_version=2)
        v2_samples = self.norm.normalize_batch(
            "v2",
            generate_synthetic_spray_samples(count=6, include_masked=False, seed=77),
            rule_v2,
        ).samples
        out = reducer.apply_streaming_shard("b2", v2_samples, rule_v2)
        self.assertEqual(out.rule_version, 2)
        self.assertEqual(out.total_valid_count, 6)

    def test_empty_batch_produces_zero_counts(self) -> None:
        reducer = TowerRingReduceService(rule_version=1)
        out = reducer.reduce_batch((), self.rule)
        self.assertEqual(out.total_valid_count, 0)
        for z in ("upper", "middle", "lower"):
            self.assertEqual(out.ring_summaries[z].count, 0)
            self.assertEqual(out.ring_summaries[z].moisture_var, 0.0)

    def test_mismatched_ring_or_version_merge_raises(self) -> None:
        reducer = TowerRingReduceService(rule_version=1)
        out1 = reducer.reduce_batch(self.samples, self.rule)
        with self.assertRaises(ValueError):
            reducer.merge_ring_states(out1.ring_states["upper"], out1.ring_states["lower"])


if __name__ == "__main__":
    unittest.main()
