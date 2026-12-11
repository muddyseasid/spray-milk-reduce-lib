"""Dedicated unit tests for atomizer_run_feed."""

from __future__ import annotations

import math
import unittest

from spray_milk_reduce.atomizer_run_feed import (
    AtomizerFeedService,
    FeedWindowPolicy,
    SpraySample,
    generate_synthetic_spray_samples,
)


def _make_sample(
    sample_id: str,
    zone: str = "upper",
    ts: int = 1_000_000,
    nozzle: str = "NZ-01",
    moisture: float = 3.2,
    enthalpy: float = 1_000_000_520.0,
    cip: bool = False,
    padding: bool = False,
) -> SpraySample:
    return SpraySample(
        sample_id=sample_id,
        nozzle_id=nozzle,
        ring_zone=zone,
        event_ts_ms=ts,
        moisture_pct=moisture,
        inlet_enthalpy_kj=enthalpy,
        exhaust_temp_c=86.0,
        speck_index=1.2,
        cip_wash_active=cip,
        is_padding=padding,
    )


class TestAtomizerRunFeed(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = AtomizerFeedService()
        self.policy = FeedWindowPolicy(watermark_ms=1_000_500, max_lateness_ms=5_000)

    def test_causal_watermark_fences_future_samples(self) -> None:
        samples = [
            _make_sample("S-1", ts=1_000_200),
            _make_sample("S-FUT", ts=1_000_501),
            _make_sample("S-EDGE", ts=1_000_500),
        ]
        res = self.svc.filter_and_order("b-causal", samples, self.policy)
        self.assertEqual([s.sample_id for s in res.valid_samples], ["S-1", "S-EDGE"])
        self.assertEqual(res.summary.future_fenced_count, 1)

    def test_late_samples_beyond_window_dropped(self) -> None:
        samples = [
            _make_sample("S-OK", ts=995_500),
            _make_sample("S-LATE", ts=995_499),
        ]
        res = self.svc.filter_and_order("b-late", samples, self.policy)
        self.assertEqual([s.sample_id for s in res.valid_samples], ["S-OK"])
        self.assertEqual(res.summary.late_dropped_count, 1)

    def test_padding_and_cip_samples_isolated(self) -> None:
        samples = [
            _make_sample("S-VALID", ts=1_000_100),
            _make_sample("S-PAD", ts=1_000_110, padding=True, moisture=99.0),
            _make_sample("S-CIP", ts=1_000_120, cip=True, moisture=70.0),
        ]
        res = self.svc.filter_and_order("b-mask", samples, self.policy)
        self.assertEqual([s.sample_id for s in res.valid_samples], ["S-VALID"])
        self.assertEqual(res.summary.masked_padding_count, 1)
        self.assertEqual(res.summary.masked_cip_count, 1)

    def test_sentinel_nan_inf_and_invalid_zone_isolated(self) -> None:
        samples = [
            _make_sample("S-OK", ts=1_000_100),
            _make_sample("S-SENT", ts=1_000_101, moisture=-999.0),
            _make_sample("S-NAN", ts=1_000_102, moisture=math.nan),
            _make_sample("S-INF", ts=1_000_103, enthalpy=math.inf),
            _make_sample("S-ZONE", zone="cone_unknown", ts=1_000_104),
        ]
        res = self.svc.filter_and_order("b-sent", samples, self.policy)
        self.assertEqual([s.sample_id for s in res.valid_samples], ["S-OK"])
        self.assertEqual(res.summary.masked_sentinel_count, 3)
        self.assertEqual(res.summary.invalid_zone_count, 1)

    def test_canonical_ordering_is_permutation_invariant(self) -> None:
        s1 = _make_sample("S-B", zone="upper", ts=1_000_200, nozzle="NZ-02")
        s2 = _make_sample("S-A", zone="lower", ts=1_000_300, nozzle="NZ-01")
        s3 = _make_sample("S-C", zone="upper", ts=1_000_100, nozzle="NZ-03")
        r1 = self.svc.filter_and_order("p1", [s1, s2, s3], self.policy)
        r2 = self.svc.filter_and_order("p2", [s3, s1, s2], self.policy)
        self.assertEqual(
            [s.sample_id for s in r1.valid_samples],
            [s.sample_id for s in r2.valid_samples],
        )

    def test_split_by_ring_zone_groups_deterministically(self) -> None:
        samples = generate_synthetic_spray_samples(count=12, include_masked=False, seed=42)
        grouped = self.svc.split_by_ring_zone(samples)
        self.assertEqual(set(grouped.keys()), {"upper", "middle", "lower"})
        self.assertEqual(sum(len(v) for v in grouped.values()), 12)

    def test_roundtrip_serialization_preserves_fields(self) -> None:
        orig = _make_sample("S-RT", zone="middle", ts=1_000_050, cip=True)
        rebuilt = SpraySample.from_dict(orig.to_dict())
        self.assertEqual(orig, rebuilt)


if __name__ == "__main__":
    unittest.main()
