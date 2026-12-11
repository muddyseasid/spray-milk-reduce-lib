"""Atomizer feed filtering, masking isolation, and canonical sorting service."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from .contracts import (
    VALID_RING_ZONES,
    FeedFilterSummary,
    FeedWindowPolicy,
    FilteredFeedBatch,
    MaskedSampleRecord,
    SpraySample,
)

_ZONE_SET = frozenset(VALID_RING_ZONES)


def _is_finite_reading(sample: SpraySample, sentinel_floor: float) -> bool:
    """Check that numeric readings are finite and above sentinel floor."""
    values = (
        sample.moisture_pct,
        sample.inlet_enthalpy_kj,
        sample.exhaust_temp_c,
        sample.speck_index,
    )
    for val in values:
        if math.isnan(val) or math.isinf(val):
            return False
    if sample.moisture_pct <= sentinel_floor or sample.inlet_enthalpy_kj <= sentinel_floor:
        return False
    return True


class AtomizerFeedService:
    """Applies causal watermarks, CIP/padding isolation, and canonical ordering."""

    def __init__(self, max_audit_records: int = 256) -> None:
        if max_audit_records < 1:
            raise ValueError("max_audit_records must be >= 1")
        self._max_audit_records = max_audit_records

    def filter_and_order(
        self,
        batch_key: str,
        samples: Iterable[SpraySample],
        policy: FeedWindowPolicy,
    ) -> FilteredFeedBatch:
        """Filter incoming samples with strict causal fence and mask isolation."""
        valid: list[SpraySample] = []
        isolated: list[MaskedSampleRecord] = []
        total = 0
        padding_cnt = 0
        cip_cnt = 0
        sentinel_cnt = 0
        future_cnt = 0
        late_cnt = 0
        zone_cnt = 0
        min_allowed_ts = policy.watermark_ms - max(0, policy.max_lateness_ms)

        for sample in samples:
            total += 1
            reason = self._classify_exclusion(sample, policy, min_allowed_ts)
            if reason is None:
                valid.append(sample)
                continue
            if reason == "padding":
                padding_cnt += 1
            elif reason == "cip_wash":
                cip_cnt += 1
            elif reason == "sentinel_or_nonfinite":
                sentinel_cnt += 1
            elif reason == "future_fenced":
                future_cnt += 1
            elif reason == "late_dropped":
                late_cnt += 1
            else:
                zone_cnt += 1
            if len(isolated) < self._max_audit_records:
                isolated.append(
                    MaskedSampleRecord(
                        sample_id=sample.sample_id,
                        ring_zone=sample.ring_zone,
                        event_ts_ms=sample.event_ts_ms,
                        reason=reason,
                    )
                )

        valid.sort(key=lambda item: item.canonical_key())
        summary = FeedFilterSummary(
            total_received=total,
            valid_count=len(valid),
            masked_padding_count=padding_cnt,
            masked_cip_count=cip_cnt,
            masked_sentinel_count=sentinel_cnt,
            future_fenced_count=future_cnt,
            late_dropped_count=late_cnt,
            invalid_zone_count=zone_cnt,
            watermark_ms=policy.watermark_ms,
        )
        return FilteredFeedBatch(
            batch_key=batch_key,
            valid_samples=tuple(valid),
            isolated_records=tuple(isolated),
            summary=summary,
        )

    def split_by_ring_zone(
        self, samples: Sequence[SpraySample]
    ) -> dict[str, tuple[SpraySample, ...]]:
        """Partition valid samples by tower ring while preserving canonical order."""
        grouped: dict[str, list[SpraySample]] = {zone: [] for zone in VALID_RING_ZONES}
        for sample in samples:
            if sample.ring_zone in grouped:
                grouped[sample.ring_zone].append(sample)
        return {
            zone: tuple(sorted(items, key=lambda item: item.canonical_key()))
            for zone, items in grouped.items()
        }

    def _classify_exclusion(
        self,
        sample: SpraySample,
        policy: FeedWindowPolicy,
        min_allowed_ts: int,
    ) -> str | None:
        if sample.is_padding:
            return "padding"
        if sample.cip_wash_active:
            return "cip_wash"
        if sample.ring_zone not in _ZONE_SET:
            return "invalid_zone"
        if not _is_finite_reading(sample, policy.sentinel_floor):
            return "sentinel_or_nonfinite"
        if sample.event_ts_ms > policy.watermark_ms:
            return "future_fenced"
        if sample.event_ts_ms < min_allowed_ts:
            return "late_dropped"
        return None


def generate_synthetic_spray_samples(
    count: int = 36,
    base_ts_ms: int = 1_735_000_000_000,
    enthalpy_offset: float = 1_000_000_000.0,
    include_masked: bool = True,
    seed: int = 9911,
) -> list[SpraySample]:
    """Generate deterministic dairy spray-dryer sensor samples for testing and demo."""
    samples: list[SpraySample] = []
    state = (seed * 1103515245 + 12345) & 0x7FFFFFFF
    for idx in range(count):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        frac = (state % 10_000) / 10_000.0
        zone = VALID_RING_ZONES[idx % len(VALID_RING_ZONES)]
        nozzle = f"NZ-{(idx % 4) + 1:02d}"
        zone_bias = {"upper": 0.42, "middle": 0.05, "lower": -0.31}[zone]
        moisture = 3.25 + zone_bias + (frac - 0.5) * 0.68
        enthalpy = enthalpy_offset + 520.0 + zone_bias * 24.0 + (frac - 0.5) * 18.0
        exhaust_temp = 86.5 - zone_bias * 4.5 + (frac - 0.5) * 2.2
        speck = 1.2 + (2.8 if zone == "lower" and idx % 7 == 0 else 0.0) + frac * 1.4
        samples.append(
            SpraySample(
                sample_id=f"SMP-{seed}-{idx:05d}",
                nozzle_id=nozzle,
                ring_zone=zone,
                event_ts_ms=base_ts_ms + idx * 120,
                moisture_pct=round(moisture, 6),
                inlet_enthalpy_kj=round(enthalpy, 6),
                exhaust_temp_c=round(exhaust_temp, 4),
                speck_index=round(speck, 4),
                cip_wash_active=False,
                is_padding=False,
            )
        )
    if include_masked:
        samples.append(
            SpraySample(
                sample_id=f"SMP-{seed}-PAD",
                nozzle_id="NZ-01",
                ring_zone="upper",
                event_ts_ms=base_ts_ms + 50,
                moisture_pct=99.9,
                inlet_enthalpy_kj=enthalpy_offset + 9999.0,
                exhaust_temp_c=140.0,
                speck_index=88.0,
                is_padding=True,
            )
        )
        samples.append(
            SpraySample(
                sample_id=f"SMP-{seed}-CIP",
                nozzle_id="NZ-02",
                ring_zone="middle",
                event_ts_ms=base_ts_ms + 80,
                moisture_pct=62.0,
                inlet_enthalpy_kj=enthalpy_offset + 410.0,
                exhaust_temp_c=65.0,
                speck_index=0.1,
                cip_wash_active=True,
            )
        )
        samples.append(
            SpraySample(
                sample_id=f"SMP-{seed}-FUT",
                nozzle_id="NZ-03",
                ring_zone="lower",
                event_ts_ms=base_ts_ms + count * 120 + 50_000,
                moisture_pct=4.8,
                inlet_enthalpy_kj=enthalpy_offset + 530.0,
                exhaust_temp_c=84.0,
                speck_index=2.0,
            )
        )
    return samples
