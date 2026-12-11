"""High-baseline shifted-center normalization service for spray-dryer rings."""

from __future__ import annotations

import math
from typing import Sequence

from spray_milk_reduce.atomizer_run_feed.contracts import (
    VALID_RING_ZONES,
    SpraySample,
)
from spray_milk_reduce.dairy_snap_wal.contracts import DairyRuleVersion

from .contracts import (
    NormalizedPowderBatch,
    NormalizedPowderSample,
    NormSpec,
    RingNormStats,
)


def _compensated_sum(values: Sequence[float]) -> float:
    """Error-compensated summation to prevent drift on small centered deltas."""
    total = 0.0
    comp = 0.0
    for val in values:
        t = total + val
        if abs(total) >= abs(val):
            comp += (total - t) + val
        else:
            comp += (val - t) + total
        total = t
    return total + comp


def _shifted_mean_and_var(values: Sequence[float]) -> tuple[float, float]:
    """Compute mean and population variance with first-element anchor shift."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    anchor = values[0]
    deltas = [v - anchor for v in values]
    mean_delta = _compensated_sum(deltas) / n
    centered = [d - mean_delta for d in deltas]
    sum_sq = _compensated_sum([c * c for c in centered])
    variance = max(0.0, sum_sq / n)
    return anchor + mean_delta, variance


class PowderHumidNormService:
    """Normalizes high-offset powder moisture & enthalpy with rule binding."""

    def __init__(self, spec: NormSpec | None = None) -> None:
        self._spec = spec or NormSpec()

    def _is_valid_sample(self, sample: SpraySample) -> bool:
        if sample.is_padding or sample.cip_wash_active:
            return False
        if sample.ring_zone not in VALID_RING_ZONES:
            return False
        nums = (
            sample.moisture_pct,
            sample.inlet_enthalpy_kj,
            sample.exhaust_temp_c,
            sample.speck_index,
        )
        for x in nums:
            if math.isnan(x) or math.isinf(x):
                return False
        if (
            sample.moisture_pct <= self._spec.sentinel_floor
            or sample.inlet_enthalpy_kj <= self._spec.sentinel_floor
        ):
            return False
        return True

    def compute_ring_stats(
        self,
        samples: Sequence[SpraySample],
        rule: DairyRuleVersion,
    ) -> dict[str, RingNormStats]:
        """Compute shifted-center ring stats guarded against empty/zero-variance."""
        grouped: dict[str, list[SpraySample]] = {z: [] for z in VALID_RING_ZONES}
        for sample in samples:
            if self._is_valid_sample(sample):
                grouped[sample.ring_zone].append(sample)

        stats: dict[str, RingNormStats] = {}
        floor = self._spec.min_std_floor
        for zone in VALID_RING_ZONES:
            items = sorted(grouped[zone], key=lambda item: item.canonical_key())
            if not items:
                stats[zone] = RingNormStats(
                    ring_zone=zone,
                    rule_version=rule.rule_version,
                    valid_count=0,
                    moisture_mean=rule.target_moisture_pct,
                    moisture_std=1.0,
                    enthalpy_mean=rule.enthalpy_baseline_kj,
                    enthalpy_std=1.0,
                    empty_guarded=True,
                    zero_variance_guarded=True,
                )
                continue

            m_mean, m_var = _shifted_mean_and_var([s.moisture_pct for s in items])
            e_mean, e_var = _shifted_mean_and_var([s.inlet_enthalpy_kj for s in items])
            m_std_raw = math.sqrt(m_var)
            e_std_raw = math.sqrt(e_var)
            zero_var = m_std_raw < floor or e_std_raw < floor
            stats[zone] = RingNormStats(
                ring_zone=zone,
                rule_version=rule.rule_version,
                valid_count=len(items),
                moisture_mean=m_mean,
                moisture_std=m_std_raw if m_std_raw >= floor else 1.0,
                enthalpy_mean=e_mean,
                enthalpy_std=e_std_raw if e_std_raw >= floor else 1.0,
                empty_guarded=False,
                zero_variance_guarded=zero_var,
            )
        return stats

    def standardize_series(self, values: Sequence[float]) -> tuple[float, ...]:
        """Safely z-score a high-offset numeric series with zero-variance guard."""
        if not values:
            return ()
        mean, var = _shifted_mean_and_var(values)
        std = math.sqrt(var)
        if std < self._spec.min_std_floor:
            return tuple(0.0 for _ in values)
        return tuple((v - mean) / std for v in values)

    def normalize_batch(
        self,
        batch_key: str,
        samples: Sequence[SpraySample],
        rule: DairyRuleVersion,
    ) -> NormalizedPowderBatch:
        """Bind active rule scales and produce canonically sorted normalized samples."""
        valid_items: list[SpraySample] = []
        masked_skipped = 0
        for sample in samples:
            if self._is_valid_sample(sample):
                valid_items.append(sample)
            else:
                masked_skipped += 1

        valid_items.sort(key=lambda item: item.canonical_key())
        ring_stats = self.compute_ring_stats(valid_items, rule)

        m_scale = max(rule.moisture_scale, self._spec.min_std_floor)
        e_scale = max(self._spec.enthalpy_scale, self._spec.min_std_floor)
        t_scale = max(self._spec.exhaust_scale_c, self._spec.min_std_floor)

        normalized: list[NormalizedPowderSample] = []
        for s in valid_items:
            normalized.append(
                NormalizedPowderSample(
                    sample_id=s.sample_id,
                    nozzle_id=s.nozzle_id,
                    ring_zone=s.ring_zone,
                    event_ts_ms=s.event_ts_ms,
                    rule_version=rule.rule_version,
                    moisture_pct=s.moisture_pct,
                    inlet_enthalpy_kj=s.inlet_enthalpy_kj,
                    norm_moisture=(s.moisture_pct - rule.target_moisture_pct) / m_scale,
                    norm_enthalpy=(s.inlet_enthalpy_kj - rule.enthalpy_baseline_kj) / e_scale,
                    exhaust_delta_norm=(s.exhaust_temp_c - self._spec.exhaust_baseline_c)
                    / t_scale,
                    speck_index=s.speck_index,
                )
            )
        return NormalizedPowderBatch(
            batch_key=batch_key,
            rule_version=rule.rule_version,
            samples=tuple(normalized),
            ring_stats=ring_stats,
            masked_skipped=masked_skipped,
        )
