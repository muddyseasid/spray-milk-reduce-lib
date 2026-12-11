"""Contracts for high-baseline shifted-center milk powder normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class NormSpec:
    """Numerical guard parameters for high-baseline ring normalization."""

    min_std_floor: float = 1e-9
    enthalpy_scale: float = 25.0
    exhaust_baseline_c: float = 86.0
    exhaust_scale_c: float = 5.0
    sentinel_floor: float = -900.0


@dataclass(frozen=True, slots=True)
class RingNormStats:
    """Shifted-center ring statistics guarded against empty and flat series."""

    ring_zone: str
    rule_version: int
    valid_count: int
    moisture_mean: float
    moisture_std: float
    enthalpy_mean: float
    enthalpy_std: float
    empty_guarded: bool
    zero_variance_guarded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "ring_zone": self.ring_zone,
            "rule_version": self.rule_version,
            "valid_count": self.valid_count,
            "moisture_mean": self.moisture_mean,
            "moisture_std": self.moisture_std,
            "enthalpy_mean": self.enthalpy_mean,
            "enthalpy_std": self.enthalpy_std,
            "empty_guarded": self.empty_guarded,
            "zero_variance_guarded": self.zero_variance_guarded,
        }


@dataclass(frozen=True, slots=True)
class NormalizedPowderSample:
    """Rule-anchored normalized sample ready for order-invariant reduction."""

    sample_id: str
    nozzle_id: str
    ring_zone: str
    event_ts_ms: int
    rule_version: int
    moisture_pct: float
    inlet_enthalpy_kj: float
    norm_moisture: float
    norm_enthalpy: float
    exhaust_delta_norm: float
    speck_index: float

    def canonical_key(self) -> tuple[str, int, str, str]:
        return (self.ring_zone, self.event_ts_ms, self.nozzle_id, self.sample_id)


@dataclass(frozen=True, slots=True)
class NormalizedPowderBatch:
    """Normalized samples and per-ring high-baseline statistics for one batch."""

    batch_key: str
    rule_version: int
    samples: tuple[NormalizedPowderSample, ...]
    ring_stats: dict[str, RingNormStats]
    masked_skipped: int
