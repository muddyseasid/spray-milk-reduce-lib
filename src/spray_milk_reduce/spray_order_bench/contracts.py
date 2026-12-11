"""Contracts for five-way parity verification, fault replay, and O(N) benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class FiveWayParityResult:
    """Numerical parity report across single, micro, full, shuffled, and sharded modes."""

    passed: bool
    rule_version: int
    valid_sample_count: int
    tolerance: float
    max_abs_delta: float
    mask_invariance_delta: float
    mode_deltas: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "rule_version": self.rule_version,
            "valid_sample_count": self.valid_sample_count,
            "tolerance": self.tolerance,
            "max_abs_delta": self.max_abs_delta,
            "mask_invariance_delta": self.mask_invariance_delta,
            "mode_deltas": dict(self.mode_deltas),
        }


@dataclass(frozen=True, slots=True)
class BenchMetrics:
    """Throughput, P95 latency, and tracemalloc O(N) memory baseline report."""

    total_items: int
    batches: int
    elapsed_ms: float
    throughput_samples_per_sec: float
    p95_batch_latency_ms: float
    peak_memory_kb: float
    bytes_per_sample: float
    linear_memory_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_samples_per_sec": round(self.throughput_samples_per_sec, 2),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 3),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "bytes_per_sample": round(self.bytes_per_sample, 2),
            "linear_memory_ok": self.linear_memory_ok,
        }


@dataclass(frozen=True, slots=True)
class FaultReplayResult:
    """End-to-end fault replay verification report."""

    passed: bool
    five_way_parity: FiveWayParityResult
    version_conflict_caught: bool
    idempotent_replay_verified: bool
    grad_version_isolated: bool
    late_retraction_max_delta: float
    extreme_scorch_weights_finite: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "five_way_parity": self.five_way_parity.to_dict(),
            "version_conflict_caught": self.version_conflict_caught,
            "idempotent_replay_verified": self.idempotent_replay_verified,
            "grad_version_isolated": self.grad_version_isolated,
            "late_retraction_max_delta": self.late_retraction_max_delta,
            "extreme_scorch_weights_finite": self.extreme_scorch_weights_finite,
        }
