"""End-to-end spray-dryer moisture reduction, WAL checkpoint, and rollback pipeline."""

from __future__ import annotations

import threading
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
from spray_milk_reduce.mixed_dynamic_packing import (
    MixedDynamicPackingService,
    PackingPolicy,
)
from spray_milk_reduce.powder_humid_norm.service import PowderHumidNormService
from spray_milk_reduce.scorch_drift_fence.service import ScorchDriftFenceService
from spray_milk_reduce.spray_order_bench.service import SprayOrderBenchService
from spray_milk_reduce.tower_ring_reduce.service import (
    TowerRingReduceService,
    ring_state_from_dict,
    ring_state_to_dict,
)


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

    def __init__(
        self,
        db_path: str = ":memory:",
        packing_policy: PackingPolicy | None = None,
        recover: bool = True,
    ) -> None:
        self._store = DairySnapWalStore(db_path=db_path)
        active = self._store.get_active_rule()
        self._feed = AtomizerFeedService()
        self._norm = PowderHumidNormService()
        self._reducer = TowerRingReduceService(rule_version=active.rule_version)
        # Dedicated streaming accumulator for the phase-2 mixed-packing path so
        # the v1 per-request ingest semantics remain byte-for-byte unchanged.
        self._packing_reducer = TowerRingReduceService(rule_version=active.rule_version)
        self._grad = InletTempAccumService(rule_version=active.rule_version)
        self._packing_grad = InletTempAccumService(rule_version=active.rule_version)
        self._fence = ScorchDriftFenceService()
        self._bench = SprayOrderBenchService()
        self._packer = MixedDynamicPackingService(packing_policy)
        self._idempotent_replay_count = 0
        self._retraction_count = 0
        self._committed_batches: dict[str, tuple[int, tuple[SpraySample, ...]]] = {}
        # Serializes concurrent HTTP submissions against the in-memory services;
        # SQLite-side locking still guards durable commits across processes.
        self._ingest_lock = threading.RLock()
        self._recovered = False
        if recover:
            self.recover_packing_state()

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
        previous_version = self._packing_reducer.rule_version
        self._reducer.reset_for_rule(rule)
        self._packing_reducer.reset_for_rule(rule)
        self._packer.reset()
        if previous_version != rule.rule_version:
            # Version isolation: discard any open mixed-packing buffers that
            # belonged to the superseded rule so they cannot pollute the new one.
            self._store.clear_packing_buffers_for_rule(previous_version)
        isolated = self._grad.isolate_for_rule_switch(rule)
        self._packing_grad.isolate_for_rule_switch(rule)
        self._checkpoint_packing_state(rule.rule_version)
        return isolated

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

    # ------------------------------------------------------------------
    # Phase 2: mixed dynamic packing path.
    # ------------------------------------------------------------------

    def configure_packing(self, policy: PackingPolicy) -> None:
        """Replace the system packing policy and persist it inside the checkpoint."""
        with self._ingest_lock:
            self._packer.configure(policy)
            active = self._store.get_active_rule()
            self._checkpoint_packing_state(active.rule_version)

    def packing_policy(self) -> PackingPolicy:
        return self._packer.policy

    def ingest_packing_sub_batch(
        self,
        run_id: str,
        batch_key: str,
        samples: Sequence[SpraySample],
        watermark_ms: int,
        expected_rule_version: int | None = None,
        max_lateness_ms: int = 60_000,
    ) -> dict[str, Any]:
        """Accept one nozzle/mixed sub-batch into a system-packed logical run."""
        with self._ingest_lock:
            active = self._store.get_active_rule()
            target_ver = (
                active.rule_version if expected_rule_version is None else expected_rule_version
            )
            if target_ver != active.rule_version:
                raise VersionConflictError(target_ver, active.rule_version)

            policy = FeedWindowPolicy(
                watermark_ms=watermark_ms,
                max_lateness_ms=max_lateness_ms,
                pack_strategy=self._packer.policy.pack_strategy,
            )
            filtered = self._feed.filter_and_order(batch_key, samples, policy)
            normed = self._norm.normalize_batch(
                batch_key, filtered.valid_samples, active
            )
            shard_out = self._packing_reducer.reduce_batch(normed.samples, active)

            # Idempotent replay of an already buffered sub-batch.
            if self._store.has_buffered_sub_batch(run_id, batch_key):
                return self._packing_accept_response(
                    run_id=run_id,
                    batch_key=batch_key,
                    filtered=filtered,
                    watermark_ms=watermark_ms,
                    idempotent_replay=True,
                    decision=None,
                )

            shard_nozzle_states = self._packing_reducer.fold_shard_nozzle_states(
                normed.samples, active.rule_version
            )
            nozzle_payload = [
                {
                    "nozzle_id": nozzle_id,
                    "state": ring_state_to_dict(state),
                }
                for (nozzle_id, _zone), state in sorted(shard_nozzle_states.items())
            ]
            ring_payload = {
                z: ring_state_to_dict(shard_out.ring_states[z])
                for z in shard_out.ring_states
            }
            event_ts = [s.event_ts_ms for s in normed.samples]
            nozzle_ids = sorted({s.nozzle_id for s in normed.samples})

            # Durable buffering before any in-memory mutation so a crash after
            # acknowledgement still allows an exact restart continuation.
            self._store.buffer_packing_sub_batch(
                run_id=run_id,
                batch_key=batch_key,
                rule_version=active.rule_version,
                sample_count=shard_out.total_valid_count,
                watermark_ms=watermark_ms,
                min_event_ts_ms=min(event_ts, default=watermark_ms),
                max_event_ts_ms=max(event_ts, default=watermark_ms),
                state={
                    "ring_states": ring_payload,
                    "nozzle_states": nozzle_payload,
                },
            )
            decision = self._packer.accept_sub_batch(
                run_id=run_id,
                batch_key=batch_key,
                rule_version=active.rule_version,
                nozzle_ids=nozzle_ids,
                event_ts_values=event_ts,
                watermark_ms=watermark_ms,
                ring_states=ring_payload,
                nozzle_states=(
                    (entry["nozzle_id"], entry["state"]) for entry in nozzle_payload
                ),
            )

            flush_result: dict[str, Any] | None = None
            if decision.flushed:
                packed_run = self._packer.flush_run(run_id, reason=decision.reason)
                if packed_run is not None:
                    flush_result = self._settle_packed_run(packed_run, active)

            response = self._packing_accept_response(
                run_id=run_id,
                batch_key=batch_key,
                filtered=filtered,
                watermark_ms=watermark_ms,
                idempotent_replay=False,
                decision=decision,
            )
            if flush_result is not None:
                response["flushed_run"] = flush_result
            return response

    def flush_packing_run(
        self, run_id: str, expected_rule_version: int | None = None
    ) -> dict[str, Any]:
        """Explicitly close a buffered logical run (e.g. producer drain signal)."""
        with self._ingest_lock:
            active = self._store.get_active_rule()
            if (
                expected_rule_version is not None
                and expected_rule_version != active.rule_version
            ):
                raise VersionConflictError(
                    expected_rule_version, active.rule_version
                )
            packed_run = self._packer.flush_run(run_id)
            if packed_run is None:
                return {
                    "run_id": run_id,
                    "flushed": False,
                    "reason": "empty_buffer",
                }
            return self._settle_packed_run(packed_run, active)

    def sweep_aged_packing_runs(self, watermark_ms: int) -> dict[str, Any]:
        """Close all runs whose oldest event has crossed the event-time age fence."""
        with self._ingest_lock:
            active = self._store.get_active_rule()
            packed_runs = self._packer.flush_aged_runs(watermark_ms)
            settled = [self._settle_packed_run(run, active) for run in packed_runs]
            return {
                "watermark_ms": watermark_ms,
                "closed_run_count": len(settled),
                "closed_runs": settled,
            }

    def _settle_packed_run(self, packed_run, rule: DairyRuleVersion) -> dict[str, Any]:
        """Merge one closed run's constant-size stats and take exactly one grad step."""
        ring_states = {
            zone: ring_state_from_dict(payload)
            for zone, payload in packed_run.ring_states.items()
        }
        nozzle_states = {
            (str(entry["nozzle_id"]), ring_state_from_dict(entry["state"]).ring_zone):
                ring_state_from_dict(entry["state"])
            for entry in packed_run.nozzle_states
        }

        # The run-level reduction feeding the temperature gradient must be a
        # self-contained view of this run only. A fresh reducer guarantees that
        # recovered global accumulator state from before a restart is never
        # double-counted into the run.
        run_reducer = TowerRingReduceService(rule_version=rule.rule_version)
        run_output = run_reducer.merge_shard_states(
            ring_states=ring_states,
            nozzle_states=nozzle_states,
            rule=rule,
        )

        # The long-lived global accumulator powers the per-nozzle moisture
        # sampling interface across the whole process lifetime.
        updated_out = self._packing_reducer.merge_shard_states(
            ring_states=ring_states,
            nozzle_states=nozzle_states,
            rule=rule,
        )

        # One logical run => one buffered gradient => one deterministic step,
        # independent of how the run was split into sub-batches on arrival.
        grad_report = self._packing_grad.accumulate_micro_batch(run_output, rule)
        grad_report = self._packing_grad.finalize_step(rule)
        drift_report = self._fence.evaluate_reduction(updated_out, rule)

        self._store.clear_packing_run(packed_run.run_id)
        run_epoch = self._store.next_packing_run_epoch(packed_run.run_id)
        self._store.record_packing_run(
            run_id=packed_run.run_id,
            rule_version=rule.rule_version,
            flush_reason=packed_run.reason,
            sub_batch_count=len(packed_run.sub_batch_keys),
            sample_count=packed_run.sample_count,
            watermark_ms=packed_run.watermark_ms,
            nozzle_ids=list(packed_run.nozzle_ids),
            run_epoch=run_epoch,
        )
        # Accumulators only mutate when a run closes; checkpoint the new
        # constant-size streaming state exactly once per flush.
        self._checkpoint_packing_state(rule.rule_version)
        return {
            "run_id": packed_run.run_id,
            "run_epoch": run_epoch,
            "flushed": True,
            "reason": packed_run.reason,
            "rule_version": rule.rule_version,
            "sub_batch_keys": list(packed_run.sub_batch_keys),
            "sub_batch_count": len(packed_run.sub_batch_keys),
            "sample_count": packed_run.sample_count,
            "nozzle_ids": list(packed_run.nozzle_ids),
            "ring_summaries": {
                z: s.to_dict() for z, s in run_output.ring_summaries.items()
            },
            "global_ring_summaries": {
                z: s.to_dict() for z, s in updated_out.ring_summaries.items()
            },
            "grad_step": (
                grad_report.last_step.to_dict() if grad_report.last_step else None
            ),
            "temp_control_state": grad_report.state.to_dict(),
            "drift_report": drift_report.to_dict(),
        }

    def _packing_accept_response(
        self,
        run_id: str,
        batch_key: str,
        filtered,
        watermark_ms: int,
        idempotent_replay: bool,
        decision,
    ) -> dict[str, Any]:
        base = {
            "run_id": run_id,
            "batch_key": batch_key,
            "rule_version": self._store.get_active_rule().rule_version,
            "watermark_ms": watermark_ms,
            "idempotent_replay": idempotent_replay,
            "received_count": (
                filtered.summary.total_received if filtered.summary else 0
            ),
            "valid_count": len(filtered.valid_samples),
            "isolated_count": len(filtered.isolated_records),
            "isolated_records": [
                {
                    "sample_id": rec.sample_id,
                    "ring_zone": rec.ring_zone,
                    "event_ts_ms": rec.event_ts_ms,
                    "reason": rec.reason,
                }
                for rec in filtered.isolated_records
            ],
        }
        if decision is not None:
            base["packing_decision"] = decision.to_dict()
        else:
            base["packing_decision"] = {
                "run_id": run_id,
                "flushed": False,
                "reason": "idempotent_replay",
                "buffered_sub_batches": len(
                    self._packer.buffered_sub_batch_keys(run_id)
                ),
            }
        return base

    def _checkpoint_packing_state(self, rule_version: int) -> None:
        # Packing buffers are already durable row-by-row in packing_buffers;
        # persist only the constant-size streaming accumulators here and let
        # recovery rebuild packer buffers from those rows, avoiding duplicated
        # JSON writes on every submission.
        self._store.save_control_checkpoint(
            rule_version=rule_version,
            reducer_state=self._packing_reducer.snapshot_streaming_state(),
            grad_state=self._packing_grad.snapshot(),
            packer_state={
                "policy": self._packer.snapshot()["policy"],
                "runs": [],
            },
        )

    def recover_packing_state(self) -> dict[str, Any]:
        """Rebuild packing buffers and accumulators from durable WAL state."""
        with self._ingest_lock:
            active = self._store.get_active_rule()
            checkpoint = self._store.load_control_checkpoint(active.rule_version)
            recovered_runs: set[str] = set()
            if checkpoint is not None:
                rule_version, ring_states, nozzle_states = (
                    TowerRingReduceService.streaming_state_from_dict(
                        checkpoint["reducer_state"]
                    )
                )
                if rule_version == active.rule_version:
                    self._packing_reducer.restore_streaming_state(
                        rule_version, ring_states, nozzle_states
                    )
                    self._packing_grad.restore(checkpoint["grad_state"])
                    # Restore only the policy; open-run buffers have a single
                    # source of truth (the durable packing_buffers rows) to
                    # avoid double-loading any sub-batch.
                    policy_payload = checkpoint["packer_state"].get("policy", {})
                else:
                    policy_payload = {}
            else:
                policy_payload = {}
            # Defensive: open-run buffers are always rebuilt from rows below.
            self._packer.reset()
            if policy_payload:
                self._packer.restore({"policy": policy_payload, "runs": []})

            # Open-run buffers are rebuilt from the durable per-sub-batch rows,
            # which also closes the crash window between insert and checkpoint.
            durable_rows = self._store.load_packing_buffers()
            recovered_sub_batches = 0
            for row in durable_rows:
                if row["rule_version"] != active.rule_version:
                    continue
                state = row["state"]
                self._packer.load_buffered_sub_batch(
                    run_id=row["run_id"],
                    batch_key=row["batch_key"],
                    rule_version=row["rule_version"],
                    nozzle_ids=self._extract_nozzle_ids(state),
                    watermark_ms=row["watermark_ms"],
                    min_event_ts_ms=row["min_event_ts_ms"],
                    max_event_ts_ms=row["max_event_ts_ms"],
                    sample_count=row["sample_count"],
                    ring_state_json=state["ring_states"],
                    nozzle_state_json=state.get("nozzle_states", []),
                )
                recovered_runs.add(row["run_id"])
                recovered_sub_batches += 1
            self._recovered = True
            return {
                "rule_version": active.rule_version,
                "recovered_open_runs": len(recovered_runs),
                "replayed_buffered_sub_batches": recovered_sub_batches,
                "durable_buffered_sub_batches": len(durable_rows),
            }

    @staticmethod
    def _extract_nozzle_ids(state: dict[str, Any]) -> list[str]:
        return sorted(
            {str(entry["nozzle_id"]) for entry in state.get("nozzle_states", [])}
        )

    def get_packing_state(self) -> dict[str, Any]:
        """Expose open runs, packing policy, and the per-nozzle moisture view."""
        with self._ingest_lock:
            active = self._store.get_active_rule()
            out = self._packing_reducer.current_output()
            open_runs = [
                {
                    "run_id": run_id,
                    "buffered_sub_batches": len(
                        self._packer.buffered_sub_batch_keys(run_id)
                    ),
                    "buffered_samples": self._packer.buffered_sample_count(run_id),
                    "observed_nozzles": sorted(self._packer.observed_nozzles(run_id)),
                }
                for run_id in self._packer.buffered_run_ids()
            ]
            return {
                "rule_version": active.rule_version,
                "pack_strategy": self._packer.policy.pack_strategy,
                "packing_policy": {
                    "expected_nozzle_count": self._packer.policy.expected_nozzle_count,
                    "max_buffered_samples": self._packer.policy.max_buffered_samples,
                    "max_buffered_sub_batches": self._packer.policy.max_buffered_sub_batches,
                    "watermark_age_ms": self._packer.policy.watermark_age_ms,
                },
                "open_runs": open_runs,
                "nozzle_moisture": out.to_nozzle_dict(),
                "temp_control_state": self._packing_grad.get_state().to_dict(),
                "packing_run_audit": self._store.list_packing_runs(limit=10),
            }

    def get_nozzle_moisture(self) -> dict[str, Any]:
        """Return the per-nozzle per-ring moisture sampling interface payload."""
        with self._ingest_lock:
            out = self._packing_reducer.current_output()
            return {
                "rule_version": out.rule_version,
                "pack_strategy": self._packer.policy.pack_strategy,
                "total_valid_count": out.total_valid_count,
                "nozzles": out.to_nozzle_dict(),
            }

    def close(self) -> None:
        self._store.close()
