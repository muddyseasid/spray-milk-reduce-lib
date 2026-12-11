"""Contracts for phase-2 mixed dynamic packing of heterogeneous nozzle reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Flush trigger reasons. The system (not the caller) decides when a logical run
# is closed, and every decision carries a machine-readable reason.
REASON_ALL_NOZZLES_REPORTED = "all_nozzles_reported"
REASON_CAPACITY_LIMIT = "capacity_limit"
REASON_WATERMARK_AGE = "watermark_age"
REASON_EXPLICIT_FLUSH = "explicit_flush"
REASON_EMPTY_BUFFER = "empty_buffer"

FLUSH_REASONS: frozenset[str] = frozenset(
    {
        REASON_ALL_NOZZLES_REPORTED,
        REASON_CAPACITY_LIMIT,
        REASON_WATERMARK_AGE,
        REASON_EXPLICIT_FLUSH,
        REASON_EMPTY_BUFFER,
    }
)


@dataclass(frozen=True, slots=True)
class PackingPolicy:
    """Deterministic event-time policy governing when sub-batches are coalesced.

    All triggers are derived from event timestamps and the supplied watermark,
    never from wall-clock time, so a full-batch replay makes identical packing
    decisions to the original split/online feed.
    """

    expected_nozzle_count: int = 4
    max_buffered_samples: int = 512
    max_buffered_sub_batches: int = 32
    watermark_age_ms: int = 60_000
    pack_strategy: str = "mixed_dynamic_nozzle"


@dataclass(frozen=True, slots=True)
class BufferedSubBatch:
    """One accepted sub-batch held inside a logical run as constant-size stats."""

    batch_key: str
    rule_version: int
    sample_count: int
    watermark_ms: int
    min_event_ts_ms: int
    max_event_ts_ms: int
    nozzle_ids: tuple[str, ...]
    ring_state_json: dict[str, Any]
    nozzle_state_json: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "rule_version": self.rule_version,
            "sample_count": self.sample_count,
            "watermark_ms": self.watermark_ms,
            "min_event_ts_ms": self.min_event_ts_ms,
            "max_event_ts_ms": self.max_event_ts_ms,
            "nozzle_ids": list(self.nozzle_ids),
            "ring_state_json": self.ring_state_json,
            "nozzle_state_json": self.nozzle_state_json,
        }


@dataclass(frozen=True, slots=True)
class PackingDecision:
    """The system's pack/continue verdict for a single sub-batch ingestion."""

    run_id: str
    flushed: bool
    reason: str
    buffered_sub_batches: int
    buffered_samples: int
    observed_nozzle_count: int
    expected_nozzle_count: int
    flushed_run_id: str | None = None
    flushed_sample_count: int = 0
    flushed_sub_batch_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "flushed": self.flushed,
            "reason": self.reason,
            "buffered_sub_batches": self.buffered_sub_batches,
            "buffered_samples": self.buffered_samples,
            "observed_nozzle_count": self.observed_nozzle_count,
            "expected_nozzle_count": self.expected_nozzle_count,
            "flushed_run_id": self.flushed_run_id,
            "flushed_sample_count": self.flushed_sample_count,
            "flushed_sub_batch_count": self.flushed_sub_batch_count,
        }


@dataclass(frozen=True, slots=True)
class PackedRun:
    """A closed logical run: all accepted sub-batches and the flush rationale."""

    run_id: str
    rule_version: int
    reason: str
    sub_batch_keys: tuple[str, ...]
    sample_count: int
    watermark_ms: int
    min_event_ts_ms: int
    max_event_ts_ms: int
    nozzle_ids: tuple[str, ...]
    ring_states: dict[str, Any] = field(default_factory=dict)
    nozzle_states: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "rule_version": self.rule_version,
            "reason": self.reason,
            "sub_batch_keys": list(self.sub_batch_keys),
            "sample_count": self.sample_count,
            "watermark_ms": self.watermark_ms,
            "min_event_ts_ms": self.min_event_ts_ms,
            "max_event_ts_ms": self.max_event_ts_ms,
            "nozzle_ids": list(self.nozzle_ids),
            "ring_states": self.ring_states,
            "nozzle_states": self.nozzle_states,
        }
