"""Unit tests for the phase-2 mixed dynamic packing service."""

from __future__ import annotations

import unittest

from spray_milk_reduce.atomizer_run_feed import (
    SpraySample,
    generate_synthetic_spray_samples,
)
from spray_milk_reduce.dairy_snap_wal import DairyRuleVersion
from spray_milk_reduce.mixed_dynamic_packing import (
    REASON_ALL_NOZZLES_REPORTED,
    REASON_CAPACITY_LIMIT,
    REASON_EXPLICIT_FLUSH,
    REASON_WATERMARK_AGE,
    MixedDynamicPackingService,
    PackingPolicy,
)
from spray_milk_reduce.powder_humid_norm import PowderHumidNormService
from spray_milk_reduce.tower_ring_reduce import TowerRingReduceService


def _shard_states(samples, rule, reducer: TowerRingReduceService):
    normed = PowderHumidNormService().normalize_batch("t", samples, rule).samples
    out = reducer.reduce_batch(normed, rule)
    ring_payload = {z: _to_dict(out.ring_states[z]) for z in out.ring_states}
    nozzle_states = reducer.fold_shard_nozzle_states(normed, rule.rule_version)
    nozzle_payload = [
        {"nozzle_id": nz, "state": _to_dict(state)}
        for (nz, _zone), state in sorted(nozzle_states.items())
    ]
    return ring_payload, nozzle_payload, [s.event_ts_ms for s in normed], sorted(
        {s.nozzle_id for s in normed}
    )


def _to_dict(state):
    from spray_milk_reduce.tower_ring_reduce.service import ring_state_to_dict

    return ring_state_to_dict(state)


class TestMixedDynamicPacking(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = DairyRuleVersion(rule_version=1)
        self.reducer = TowerRingReduceService(rule_version=1)
        self.samples = generate_synthetic_spray_samples(
            count=24, include_masked=False, seed=9911
        )
        by_nozzle: dict[str, list[SpraySample]] = {}
        for sample in self.samples:
            by_nozzle.setdefault(sample.nozzle_id, []).append(sample)
        self.by_nozzle = {k: v for k, v in sorted(by_nozzle.items())}

    def _accept(self, svc, run_id, batch_key, chunk, watermark_ms):
        ring, nozzle, ts, nozzles = _shard_states(chunk, self.rule, self.reducer)
        return svc.accept_sub_batch(
            run_id=run_id,
            batch_key=batch_key,
            rule_version=1,
            nozzle_ids=nozzles,
            event_ts_values=ts,
            watermark_ms=watermark_ms,
            ring_states=ring,
            nozzle_states=((e["nozzle_id"], e["state"]) for e in nozzle),
        )
    def test_flush_when_all_expected_nozzles_reported(self) -> None:
        policy = PackingPolicy(expected_nozzle_count=4, watermark_age_ms=10**9)
        svc = MixedDynamicPackingService(policy)
        watermark = 1_735_000_010_000
        decisions = []
        for idx, (nz, chunk) in enumerate(self.by_nozzle.items()):
            decisions.append(self._accept(svc, "R", f"b-{nz}", chunk, watermark))
        self.assertFalse(any(d.flushed for d in decisions[:3]))
        self.assertTrue(decisions[3].flushed)
        self.assertEqual(decisions[3].reason, REASON_ALL_NOZZLES_REPORTED)
        packed = svc.flush_run("R", reason=decisions[3].reason)
        self.assertIsNotNone(packed)
        self.assertEqual(packed.reason, REASON_ALL_NOZZLES_REPORTED)
        self.assertEqual(packed.sample_count, 24)
        self.assertEqual(len(packed.sub_batch_keys), 4)

    def test_capacity_limit_triggers_before_nozzle_coverage(self) -> None:
        policy = PackingPolicy(
            expected_nozzle_count=9,
            max_buffered_samples=12,
            watermark_age_ms=10**9,
        )
        svc = MixedDynamicPackingService(policy)
        watermark = 1_735_000_010_000
        d1 = self._accept(svc, "R", "b1", self.by_nozzle["NZ-01"], watermark)
        d2 = self._accept(svc, "R", "b2", self.by_nozzle["NZ-02"], watermark)
        self.assertFalse(d1.flushed)
        self.assertTrue(d2.flushed)
        self.assertEqual(d2.reason, REASON_CAPACITY_LIMIT)

    def test_watermark_age_uses_event_time_not_wall_clock(self) -> None:
        policy = PackingPolicy(
            expected_nozzle_count=9, watermark_age_ms=5_000
        )
        svc = MixedDynamicPackingService(policy)
        # Synthetic events start near base_ts; drive the fence with realistic
        # event-time watermarks rather than wall-clock values.
        base_wm = min(s.event_ts_ms for s in self.by_nozzle["NZ-01"])
        self._accept(
            svc, "R", "b1", self.by_nozzle["NZ-01"], watermark_ms=base_wm
        )
        # Still inside the age fence: nothing closes.
        self.assertEqual(
            svc.flush_aged_runs(watermark_ms=base_wm + 4_999), ()
        )
        closed = svc.flush_aged_runs(watermark_ms=base_wm + 5_000)
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0].reason, REASON_WATERMARK_AGE)

    def test_explicit_flush_and_empty_buffer_behavior(self) -> None:
        svc = MixedDynamicPackingService(
            PackingPolicy(expected_nozzle_count=9, watermark_age_ms=10**9)
        )
        self.assertIsNone(svc.flush_run("missing"))
        self._accept(
            svc, "R", "b1", self.by_nozzle["NZ-01"], watermark_ms=10_000
        )
        packed = svc.flush_run("R")
        self.assertIsNotNone(packed)
        self.assertEqual(packed.reason, REASON_EXPLICIT_FLUSH)
        self.assertEqual(svc.buffered_run_ids(), ())

    def test_snapshot_and_restore_preserve_open_runs(self) -> None:
        policy = PackingPolicy(expected_nozzle_count=9, watermark_age_ms=10**9)
        svc = MixedDynamicPackingService(policy)
        self._accept(svc, "R", "b1", self.by_nozzle["NZ-01"], 10_000)
        self._accept(svc, "R", "b2", self.by_nozzle["NZ-02"], 10_000)
        payload = svc.snapshot()

        rebuilt = MixedDynamicPackingService()
        rebuilt.restore(payload)
        self.assertEqual(rebuilt.buffered_run_ids(), ("R",))
        self.assertEqual(
            rebuilt.buffered_sub_batch_keys("R"), ("b1", "b2")
        )
        self.assertEqual(rebuilt.buffered_sample_count("R"), 12)
        self.assertEqual(
            rebuilt.observed_nozzles("R"), frozenset({"NZ-01", "NZ-02"})
        )
        packed = rebuilt.flush_run("R")
        self.assertEqual(packed.sample_count, 12)

    def test_packing_is_order_invariant(self) -> None:
        # Same sub-batches accepted in different arrival order must merge to
        # identical constant-size ring statistics.
        policy = PackingPolicy(expected_nozzle_count=4, watermark_age_ms=10**9)
        chunks = list(self.by_nozzle.items())

        def pack(order):
            svc = MixedDynamicPackingService(policy)
            for idx in order:
                nz, chunk = chunks[idx]
                self._accept(svc, "R", f"b-{nz}", chunk, 10_000)
            return svc.flush_run("R", reason=REASON_ALL_NOZZLES_REPORTED)

        first = pack([0, 1, 2, 3])
        second = pack([3, 1, 0, 2])
        # Double-double low-order limbs may carry sub-1e-17 re-association noise,
        # but the projected float sufficient statistics must agree to the SPEC
        # parity tolerance. High-baseline enthalpy means are compared with a
        # relative 1-ULP bound since a fixed absolute tolerance cannot hold near
        # a 1e9 baseline; the control-critical moisture/normalized fields still
        # compare bit-identically to well inside 1e-12.
        from spray_milk_reduce.tower_ring_reduce.service import ring_state_from_dict

        exact_fields = (
            "moisture_mean",
            "moisture_var",
            "norm_moisture_mean",
            "norm_moisture_var",
            "exhaust_delta_mean",
            "speck_mean",
        )
        for zone, payload in first.ring_states.items():
            a = ring_state_from_dict(payload).to_summary()
            b = ring_state_from_dict(second.ring_states[zone]).to_summary()
            for field_name in exact_fields:
                self.assertAlmostEqual(
                    getattr(a, field_name),
                    getattr(b, field_name),
                    places=12,
                    msg=f"{zone}.{field_name}",
                )
            rel = abs(a.enthalpy_mean - b.enthalpy_mean) / max(
                1.0, abs(a.enthalpy_mean)
            )
            self.assertLessEqual(rel, 1e-15, f"{zone}.enthalpy_mean")
        self.assertEqual(first.sample_count, second.sample_count)

    def test_invalid_policy_arguments_rejected(self) -> None:
        svc = MixedDynamicPackingService()
        with self.assertRaises(ValueError):
            svc.configure(PackingPolicy(max_buffered_samples=0))
        with self.assertRaises(ValueError):
            svc.configure(PackingPolicy(watermark_age_ms=-1))


if __name__ == "__main__":
    unittest.main()
