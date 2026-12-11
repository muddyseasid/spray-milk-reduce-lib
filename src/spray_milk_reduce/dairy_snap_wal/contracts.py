"""Contracts for SQLite WAL calibration rules, commits, and snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class VersionConflictError(RuntimeError):
    """Raised when an optimistic-lock commit observes a mismatched rule version."""

    def __init__(self, expected_version: int, active_version: int) -> None:
        self.expected_version = expected_version
        self.active_version = active_version
        super().__init__(
            f"Rule version conflict: expected v{expected_version}, active is v{active_version}"
        )


@dataclass(frozen=True, slots=True)
class DairyRuleVersion:
    """Calibration parameter bundle propagated across downstream modules."""

    rule_version: int
    formula_code: str = "WMP-26"
    target_moisture_pct: float = 3.25
    enthalpy_baseline_kj: float = 1_000_000_520.0
    moisture_scale: float = 0.5
    grad_decay: float = 0.92
    max_grad_norm: float = 1.5
    scorch_threshold: float = 0.55
    mode: str = "active"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "formula_code": self.formula_code,
            "target_moisture_pct": self.target_moisture_pct,
            "enthalpy_baseline_kj": self.enthalpy_baseline_kj,
            "moisture_scale": self.moisture_scale,
            "grad_decay": self.grad_decay,
            "max_grad_norm": self.max_grad_norm,
            "scorch_threshold": self.scorch_threshold,
            "mode": self.mode,
        }


@dataclass(frozen=True, slots=True)
class RingCommitRecord:
    """Committed micro-batch entry stored in ring_commits."""

    batch_key: str
    rule_version: int
    sample_count: int
    payload_digest: str
    watermark_ms: int
    retracted: bool
    committed_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "rule_version": self.rule_version,
            "sample_count": self.sample_count,
            "payload_digest": self.payload_digest,
            "watermark_ms": self.watermark_ms,
            "retracted": self.retracted,
            "committed_at_ms": self.committed_at_ms,
        }


@dataclass(frozen=True, slots=True)
class TowerSnapshotRecord:
    """Persisted tower state snapshot keyed by rule_version and batch_key."""

    snapshot_id: int
    batch_key: str
    rule_version: int
    digest: str
    ring_summary: dict[str, Any]
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "batch_key": self.batch_key,
            "rule_version": self.rule_version,
            "digest": self.digest,
            "ring_summary": self.ring_summary,
            "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True, slots=True)
class WalCommitResult:
    """Result returned by an idempotent WAL batch commit."""

    batch_key: str
    rule_version: int
    digest: str
    idempotent_replay: bool
    snapshot_id: int
