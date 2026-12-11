"""End-to-end spray-dryer moisture reduction, WAL checkpoint, and rollback pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from spray_milk_reduce.atomizer_run_feed.contracts import (
    FeedWindowPolicy,
    SpraySample,
)
from spray_milk_reduce.atomizer_run_feed.service import AtomizerFeedService
from spray_milk_reduce.dairy_snap_wal.contracts import (
    DairyRuleVersion,
    VersionConflictError,
)
from spray_milk_reduce.dairy_snap_wal.service import DairySnapWalStore
from spray_milk_reduce.inlet_temp_accum.service import InletTempAccumService
from spray_milk_reduce.powder_humid_norm.service import PowderHumidNormService
from spray_milk_reduce.scorch_drift_fence.service import ScorchDriftFenceService
from spray_milk_reduce.spray_order_bench.service import SprayOrderBenchService
from spray_milk_reduce.tower_ring_reduce.service import TowerRingReduceService


@dataclass(frozen=True, slots=True)
class PipelineRunResult:
    """Structured diagnostic output produced by processing a tower batch."""

    batch_key: str
    rule_version: int
    idempotent_replay: bool
    checkpoint_digest: str
    snapshot_id: int
    watermark_ms: int
    received_count: int
    valid_count: int
    isolated_count: int
    ring_summaries: dict[str, dict[str, Any]]
    grad_step: dict[str, Any] | None
    drift_report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "rule_version": self.rule_version,
            "idempotent_replay": self.idempotent_replay,
            "checkpoint_digest": self.checkpoint_digest,
            "snapshot_id": self.snapshot_id,
            "watermark_ms": self.watermark_ms,
            "received_count": self.received_count,
            "valid_count": self.valid_count,
            "isolated_count": self.isolated_count,
            "ring_summaries": self.ring_summaries,
            "grad_step": self.grad_step,
            "drift_report": self.drift_report,
        }


class SprayMilkPipeline:
    """Coordinates all 7 domain modules with active rule-version propagation."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._store = DairySnapWalStore(db_path=db_path)
        active = self._store.get_active_rule()
        self._feed = AtomizerFeedService()
        self._norm = PowderHumidNormService()
        self._reducer = TowerRingReduceService(rule_version=active.rule_version)
        self._grad = InletTempAccumService(rule_version=active.rule_version)
        self._fence = ScorchDriftFenceService()
        self._bench = SprayOrderBenchService()
        self._idempotent_replay_count = 0
        self._retraction_count = 0
        self._committed_batches: dict[str, tuple[int, tuple[SpraySample, ...]]] = {}

    @property
    def store(self) -> DairySnapWalStore:
        return self._store

    def active_rule(self) -> DairyRuleVersion:
        return self._store.get_active_rule()

    def register_rule(self, rule: DairyRuleVersion, activate: bool = True) -> DairyRuleVersion:
        """Register a new calibration rule version and propagate to downstream modules."""
        registered = self._store.register_rule_version(rule, activate=activate)
        if activate:
            self._propagate_rule_switch(registered)
        return registered

    def rollback_to_version(self, target_version: int) -> dict[str, Any]:
        """Switch or roll back active rule version and isolate stale accumulators."""
        restored = self._store.activate_rule_version(target_version)
        isolated = self._propagate_rule_switch(restored)
        return {
            "active_rule": restored.to_dict(),
            "stale_accumulator_isolated": isolated,
            "temp_control_state": self._grad.get_state().to_dict(),
        }

    def _propagate_rule_switch(self, rule: DairyRuleVersion) -> bool:
        self._reducer.reset_for_rule(rule)
        return self._grad.isolate_for_rule_switch(rule)

    def ingest_batch(
        self,
        batch_key: str,
        samples: Sequence[SpraySample],
        watermark_ms: int,
        expected_rule_version: int | None = None,
        max_lateness_ms: int = 60_000,
    ) -> PipelineRunResult:
        """Execute full 5-stage spray-dryer batch alignment and WAL commit."""
        active = self._store.get_active_rule()
        target_ver = active.rule_version if expected_rule_version is None else expected_rule_version
        if target_ver != active.rule_version:
            raise VersionConflictError(target_ver, active.rule_version)

        policy = FeedWindowPolicy(
            watermark_ms=watermark_ms,
            max_lateness_ms=max_lateness_ms,
        )
        filtered = self._feed.filter_and_order(batch_key, samples, policy)
        normed = self._norm.normalize_batch(batch_key, filtered.valid_samples, active)
        batch_reduction = self._reducer.reduce_batch(normed.samples, active)

        commit = self._store.commit_ring_batch(
            batch_key=batch_key,
            expected_rule_version=target_ver,
            sample_count=batch_reduction.total_valid_count,
            watermark_ms=watermark_ms,
            ring_summary=batch_reduction.to_summary_dict(),
        )

        if commit.idempotent_replay:
            self._idempotent_replay_count += 1
            current_out = self._reducer.current_output()
            drift = self._fence.evaluate_reduction(current_out, active)
            last_step = self._grad.get_state().to_dict()
            return PipelineRunResult(
                batch_key=batch_key,
                rule_version=commit.rule_version,
                idempotent_replay=True,
                checkpoint_digest=commit.digest,
                snapshot_id=commit.snapshot_id,
                watermark_ms=watermark_ms,
                received_count=filtered.summary.total_received if filtered.summary else len(samples),
                valid_count=len(filtered.valid_samples),
                isolated_count=len(filtered.isolated_records),
                ring_summaries={z: s.to_dict() for z, s in current_out.ring_summaries.items()},
                grad_step=last_step,
                drift_report=drift.to_dict(),
            )

        updated_out = self._reducer.apply_streaming_shard(batch_key, normed.samples, active)
        grad_report = self._grad.apply_full_step(batch_reduction, active)
        drift_report = self._fence.evaluate_reduction(updated_out, active)
        self._committed_batches[batch_key] = (active.rule_version, filtered.valid_samples)

        return PipelineRunResult(
            batch_key=batch_key,
            rule_version=commit.rule_version,
            idempotent_replay=False,
            checkpoint_digest=commit.digest,
            snapshot_id=commit.snapshot_id,
            watermark_ms=watermark_ms,
            received_count=filtered.summary.total_received if filtered.summary else len(samples),
            valid_count=len(filtered.valid_samples),
            isolated_count=len(filtered.isolated_records),
            ring_summaries={z: s.to_dict() for z, s in updated_out.ring_summaries.items()},
            grad_step=grad_report.last_step.to_dict() if grad_report.last_step else None,
            drift_report=drift_report.to_dict(),
        )

    def retract_batch(self, batch_key: str) -> dict[str, Any]:
        """Retract a previously committed late shard from streaming state and WAL."""
        entry = self._committed_batches.get(batch_key)
        if entry is None:
            raise KeyError(f"Unknown or uncached batch_key: {batch_key}")
        batch_ver, raw_valid = entry
        active = self._store.get_active_rule()
        if batch_ver != active.rule_version:
            raise VersionConflictError(batch_ver, active.rule_version)
        normed = self._norm.normalize_batch(batch_key, raw_valid, active)
        res = self._reducer.retract_shard(batch_key, normed.samples, active)
        self._store.mark_batch_retracted(batch_key)
        self._retraction_count += 1
        self._committed_batches.pop(batch_key, None)
        return {
            "retracted_batch_key": batch_key,
            "retracted_count": res.retracted_count,
            "rule_version": active.rule_version,
            "ring_summaries": {
                z: s.to_dict() for z, s in res.updated_output.ring_summaries.items()
            },
        }

    def get_state(self) -> dict[str, Any]:
        """Return consolidated active rule, ring summaries, gradient, and drift state."""
        active = self._store.get_active_rule()
        out = self._reducer.current_output()
        snap = self._store.get_latest_snapshot(active.rule_version)
        drift = self._fence.last_report()
        return {
            "active_rule": active.to_dict(),
            "tower_reduction": out.to_summary_dict(),
            "temp_control_state": self._grad.get_state().to_dict(),
            "last_drift_report": drift.to_dict() if drift else None,
            "latest_snapshot": snap.to_dict() if snap else None,
        }

    def get_audit(self, limit: int = 20) -> dict[str, Any]:
        """Return WAL commit audit log, replay/retraction counters, and rule version."""
        commits = self._store.list_commits(limit=limit)
        return {
            "active_rule_version": self._store.get_active_rule().rule_version,
            "commit_count": len(commits),
            "idempotent_replay_count": self._idempotent_replay_count,
            "retraction_count": self._retraction_count,
            "commits": [c.to_dict() for c in commits],
        }

    def run_parity_check(
        self, samples: Sequence[SpraySample], watermark_ms: int
    ) -> dict[str, Any]:
        """Run 5-way order/partition parity verification under the active rule."""
        active = self._store.get_active_rule()
        return self._bench.verify_five_way_parity(
            samples, active, watermark_ms=watermark_ms
        ).to_dict()

    def close(self) -> None:
        self._store.close()
