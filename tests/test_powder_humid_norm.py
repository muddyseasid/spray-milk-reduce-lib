"""Dedicated unit tests for powder_humid_norm."""

from __future__ import annotations

import math
import unittest

from spray_milk_reduce.atomizer_run_feed import SpraySample
from spray_milk_reduce.dairy_snap_wal import DairyRuleVersion
from spray_milk_reduce.powder_humid_norm import NormSpec, PowderHumidNormService


def _sample(
    sid: str,
    zone: str,
    moisture: float,
    enthalpy: float,
    ts: int = 1000,
    padding: bool = False,
    cip: bool = False,
) -> SpraySample:
    return SpraySample(
        sample_id=sid,
        nozzle_id="NZ-01",
        ring_zone=zone,
        event_ts_ms=ts,
        moisture_pct=moisture,
        inlet_enthalpy_kj=enthalpy,
        exhaust_temp_c=86.0,
        speck_index=1.0,
        cip_wash_active=cip,
        is_padding=padding,
    )


class TestPowderHumidNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PowderHumidNormService(NormSpec())
        self.rule = DairyRuleVersion(
            rule_version=1,
            target_moisture_pct=3.25,
            enthalpy_baseline_kj=1_000_000_520.0,
            moisture_scale=0.5,
        )

    def test_high_offset_avoids_catastrophic_cancellation(self) -> None:
        base_vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        shifted_vals = [1e9 + v for v in base_vals]
        z_base = self.svc.standardize_series(base_vals)
        z_shift = self.svc.standardize_series(shifted_vals)
        for a, b in zip(z_base, z_shift):
            self.assertAlmostEqual(a, b, places=10)

    def test_high_offset_ring_stats_std_matches_unshifted(self) -> None:
        raw_low = [_sample(f"L{i}", "upper", 3.0 + i * 0.1, 500.0 + i * 2.0, ts=i) for i in range(6)]
        raw_hi = [
            _sample(f"H{i}", "upper", 3.0 + i * 0.1, 1e9 + 500.0 + i * 2.0, ts=i)
            for i in range(6)
        ]
        st_low = self.svc.compute_ring_stats(raw_low, self.rule)["upper"]
        st_hi = self.svc.compute_ring_stats(raw_hi, self.rule)["upper"]
        self.assertAlmostEqual(st_low.enthalpy_std, st_hi.enthalpy_std, places=9)
        self.assertAlmostEqual(st_hi.enthalpy_mean - 1e9, st_low.enthalpy_mean, places=7)

    def test_empty_ring_is_guarded_without_nan(self) -> None:
        samples = [_sample("U1", "upper", 3.2, 1e9 + 520.0)]
        stats = self.svc.compute_ring_stats(samples, self.rule)
        self.assertTrue(stats["middle"].empty_guarded)
        self.assertTrue(stats["lower"].empty_guarded)
        self.assertEqual(stats["middle"].valid_count, 0)
        self.assertTrue(math.isfinite(stats["middle"].moisture_std))

    def test_zero_variance_flat_series_is_guarded(self) -> None:
        flat = [_sample(f"F{i}", "middle", 3.4, 1e9 + 515.0, ts=i) for i in range(5)]
        stats = self.svc.compute_ring_stats(flat, self.rule)["middle"]
        self.assertTrue(stats.zero_variance_guarded)
        self.assertEqual(stats.moisture_std, 1.0)
        self.assertEqual(self.svc.standardize_series([5.0, 5.0, 5.0]), (0.0, 0.0, 0.0))

    def test_padding_and_cip_contribute_strictly_zero(self) -> None:
        clean = [
            _sample("A", "lower", 3.1, 1e9 + 510.0, ts=1),
            _sample("B", "lower", 3.5, 1e9 + 530.0, ts=2),
        ]
        polluted = clean + [
            _sample("PAD", "lower", 500.0, 1e9 + 99999.0, ts=3, padding=True),
            _sample("CIP", "lower", 99.0, 1e9 + 1.0, ts=4, cip=True),
        ]
        b_clean = self.svc.normalize_batch("clean", clean, self.rule)
        b_polluted = self.svc.normalize_batch("polluted", polluted, self.rule)
        self.assertEqual(b_polluted.masked_skipped, 2)
        self.assertEqual(b_clean.ring_stats["lower"], b_polluted.ring_stats["lower"])
        self.assertEqual(b_clean.samples, b_polluted.samples)

    def test_rule_version_scales_propagate_to_normalized_samples(self) -> None:
        rule_v2 = DairyRuleVersion(
            rule_version=2,
            target_moisture_pct=3.0,
            enthalpy_baseline_kj=1e9 + 500.0,
            moisture_scale=0.25,
        )
        items = [_sample("X1", "upper", 3.5, 1e9 + 525.0)]
        batch = self.svc.normalize_batch("rv2", items, rule_v2)
        self.assertEqual(batch.rule_version, 2)
        self.assertAlmostEqual(batch.samples[0].norm_moisture, 2.0, places=12)
        self.assertAlmostEqual(batch.samples[0].norm_enthalpy, 1.0, places=12)

    def test_empty_series_standardize_returns_empty_tuple(self) -> None:
        self.assertEqual(self.svc.standardize_series([]), ())


if __name__ == "__main__":
    unittest.main()
