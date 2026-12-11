"""Contracts for spray-dryer atomizer feed ingestion and causal filtering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VALID_RING_ZONES: tuple[str, ...] = ("upper", "middle", "lower")


@dataclass(frozen=True, slots=True)
class SpraySample:
    """Single sensor sample captured from a spray-dryer ring zone."""

    sample_id: str
    nozzle_id: str
    ring_zone: str
    event_ts_ms: int
    moisture_pct: float
    inlet_enthalpy_kj: float
    exhaust_temp_c: float
    speck_index: float
    cip_wash_active: bool = False
    is_padding: bool = False

    def canonical_key(self) -> tuple[str, int, str, str]:
        """Deterministic canonical key invariant to ingestion ordering."""
        return (self.ring_zone, self.event_ts_ms, self.nozzle_id, self.sample_id)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SpraySample:
        """Build a typed sample from a JSON payload mapping."""
        return cls(
            sample_id=str(raw["sample_id"]),
            nozzle_id=str(raw.get("nozzle_id", "NZ-01")),
            ring_zone=str(raw["ring_zone"]),
            event_ts_ms=int(raw["event_ts_ms"]),
            moisture_pct=float(raw["moisture_pct"]),
            inlet_enthalpy_kj=float(raw["inlet_enthalpy_kj"]),
            exhaust_temp_c=float(raw.get("exhaust_temp_c", 86.0)),
            speck_index=float(raw.get("speck_index", 0.0)),
            cip_wash_active=bool(raw.get("cip_wash_active", False)),
            is_padding=bool(raw.get("is_padding", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize sample fields into plain JSON-compatible types."""
        return {
            "sample_id": self.sample_id,
            "nozzle_id": self.nozzle_id,
            "ring_zone": self.ring_zone,
            "event_ts_ms": self.event_ts_ms,
            "moisture_pct": self.moisture_pct,
            "inlet_enthalpy_kj": self.inlet_enthalpy_kj,
            "exhaust_temp_c": self.exhaust_temp_c,
            "speck_index": self.speck_index,
            "cip_wash_active": self.cip_wash_active,
            "is_padding": self.is_padding,
        }


@dataclass(frozen=True, slots=True)
class FeedWindowPolicy:
    """Causal watermark fence and masking policy for incoming tower batches."""

    watermark_ms: int
    max_lateness_ms: int = 60_000
    sentinel_floor: float = -900.0
    pack_strategy: str = "canonical_ring"


@dataclass(frozen=True, slots=True)
class MaskedSampleRecord:
    """Audit record for a sample isolated by mask or causal fence."""

    sample_id: str
    ring_zone: str
    event_ts_ms: int
    reason: str


@dataclass(frozen=True, slots=True)
class FeedFilterSummary:
    """Counts summarizing ingestion filtering and masking decisions."""

    total_received: int
    valid_count: int
    masked_padding_count: int
    masked_cip_count: int
    masked_sentinel_count: int
    future_fenced_count: int
    late_dropped_count: int
    invalid_zone_count: int
    watermark_ms: int


@dataclass(frozen=True, slots=True)
class FilteredFeedBatch:
    """Canonically sorted valid samples plus isolated mask audit records."""

    batch_key: str
    valid_samples: tuple[SpraySample, ...]
    isolated_records: tuple[MaskedSampleRecord, ...] = field(default_factory=tuple)
    summary: FeedFilterSummary | None = None
