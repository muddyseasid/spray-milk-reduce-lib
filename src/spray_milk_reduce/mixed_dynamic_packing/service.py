"""Mixed dynamic packing service: system-decided, event-time deterministic batching.

The packer buffers heterogeneous nozzle sub-batches (each held only as
constant-size double-double sufficient statistics) and decides *when* a logical
run is closed. Every decision is a pure function of event timestamps, the
current watermark, buffered volume, and observed nozzle coverage, so a
full-batch replay reaches the same flush points and therefore the same
temperature-control steps as the online split feed.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from spray_milk_reduce.tower_ring_reduce.service import (
    TowerRingReduceService,
    ring_state_from_dict,
    ring_state_to_dict,
)

from .contracts import (
    FLUSH_REASONS,
    REASON_ALL_NOZZLES_REPORTED,
    REASON_CAPACITY_LIMIT,
    REASON_EXPLICIT_FLUSH,
    REASON_WATERMARK_AGE,
    BufferedSubBatch,
    PackedRun,
    PackingDecision,
    PackingPolicy,
)


def _merge_state_payloads(rule_version: int, a: dict, b: dict) -> dict:
    """Associatively merge two serialized ring accumulator-state payloads."""
    reducer = TowerRingReduceService(rule_version=rule_version)
    return ring_state_to_dict(
        reducer.merge_ring_states(ring_state_from_dict(a), ring_state_from_dict(b))
    )


class MixedDynamicPackingService:
    """Buffers sub-batch sufficient statistics and emits deterministic pack runs."""

    def __init__(self, policy: PackingPolicy | None = None) -> None:
        self._policy = policy or PackingPolicy()
        self._buffers: dict[str, list[BufferedSubBatch]] = {}
        self._run_nozzles: dict[str, set[str]] = {}
        self._run_sample_count: dict[str, int] = {}
        self._rule_versions: dict[str, int] = {}

    @property
    def policy(self) -> PackingPolicy:
        return self._policy

    def configure(self, policy: PackingPolicy) -> None:
        """Replace the packing policy (applies to subsequent accept calls)."""
        if policy.max_buffered_samples < 1 or policy.max_buffered_sub_batches < 1:
            raise ValueError("packing capacity limits must be >= 1")
        if policy.watermark_age_ms < 0:
            raise ValueError("watermark_age_ms must be non-negative")
        self._policy = policy

    def buffered_run_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._buffers.keys()))

    def buffered_sub_batch_keys(self, run_id: str) -> tuple[str, ...]:
        """Return the batch keys currently buffered for one open run."""
        return tuple(sub.batch_key for sub in self._buffers.get(run_id, ()))

    def buffered_sample_count(self, run_id: str) -> int:
        return self._run_sample_count.get(run_id, 0)

    def observed_nozzles(self, run_id: str) -> frozenset[str]:
        return frozenset(self._run_nozzles.get(run_id, frozenset()))

    def accept_sub_batch(
        self,
        run_id: str,
        batch_key: str,
        rule_version: int,
        nozzle_ids: Sequence[str],
        event_ts_values: Sequence[int],
        watermark_ms: int,
        ring_states: dict[str, Any],
        nozzle_states: Iterable[tuple[str, dict[str, Any]]],
    ) -> PackingDecision:
        """Buffer one sub-batch's constant-size stats and evaluate flush triggers."""
        policy = self._policy
        buffer = self._buffers.setdefault(run_id, [])
        observed = self._run_nozzles.setdefault(run_id, set())
        if run_id not in self._rule_versions:
            self._rule_versions[run_id] = int(rule_version)

        sample_count = sum(
            int(state.get("count", 0)) for state in ring_states.values()
        )
        max_event_ts = max(event_ts_values, default=watermark_ms)
        min_event_ts = min(event_ts_values, default=watermark_ms)
        nozzle_state_json = [
            {"nozzle_id": str(nozzle_id), "state": state}
            for nozzle_id, state in nozzle_states
        ]
        sub_batch = BufferedSubBatch(
            batch_key=str(batch_key),
            rule_version=int(rule_version),
            sample_count=sample_count,
            watermark_ms=int(watermark_ms),
            min_event_ts_ms=int(min_event_ts),
            max_event_ts_ms=int(max_event_ts),
            nozzle_ids=tuple(sorted({str(n) for n in nozzle_ids})),
            ring_state_json={z: state for z, state in ring_states.items()},
            nozzle_state_json=nozzle_state_json,
        )
        buffer.append(sub_batch)
        observed.update(sub_batch.nozzle_ids)
        self._run_sample_count[run_id] = self._run_sample_count.get(run_id, 0) + sample_count

        buffered_samples = self._run_sample_count[run_id]
        reason = self._evaluate_flush_reason(run_id, watermark_ms, max_event_ts)

        return PackingDecision(
            run_id=run_id,
            flushed=reason is not None,
            reason=reason if reason is not None else "buffered",
            buffered_sub_batches=len(buffer),
            buffered_samples=buffered_samples,
            observed_nozzle_count=len(observed),
            expected_nozzle_count=policy.expected_nozzle_count,
            flushed_run_id=run_id if reason is not None else None,
            flushed_sample_count=buffered_samples if reason is not None else 0,
            flushed_sub_batch_count=len(buffer) if reason is not None else 0,
        )

    def _evaluate_flush_reason(
        self, run_id: str, watermark_ms: int, latest_event_ts_ms: int
    ) -> str | None:
        """Apply fixed-priority, event-time-only flush triggers."""
        policy = self._policy
        observed = self._run_nozzles.get(run_id, set())
        if len(observed) >= policy.expected_nozzle_count:
            return REASON_ALL_NOZZLES_REPORTED
        if self._run_sample_count.get(run_id, 0) >= policy.max_buffered_samples:
            return REASON_CAPACITY_LIMIT
        if len(self._buffers.get(run_id, ())) >= policy.max_buffered_sub_batches:
            return REASON_CAPACITY_LIMIT
        oldest_ts = min(
            (sub.min_event_ts_ms for sub in self._buffers.get(run_id, ())),
            default=latest_event_ts_ms,
        )
        if watermark_ms - oldest_ts >= policy.watermark_age_ms:
            return REASON_WATERMARK_AGE
        return None

    def load_buffered_sub_batch(
        self,
        run_id: str,
        batch_key: str,
        rule_version: int,
        nozzle_ids: Sequence[str],
        watermark_ms: int,
        min_event_ts_ms: int,
        max_event_ts_ms: int,
        sample_count: int,
        ring_state_json: dict[str, Any],
        nozzle_state_json: list[dict[str, Any]],
    ) -> None:
        """Rebuild one open-run sub-batch from a durable row (restart recovery)."""
        sub_batch = BufferedSubBatch(
            batch_key=str(batch_key),
            rule_version=int(rule_version),
            sample_count=int(sample_count),
            watermark_ms=int(watermark_ms),
            min_event_ts_ms=int(min_event_ts_ms),
            max_event_ts_ms=int(max_event_ts_ms),
            nozzle_ids=tuple(sorted({str(n) for n in nozzle_ids})),
            ring_state_json=dict(ring_state_json),
            nozzle_state_json=list(nozzle_state_json),
        )
        self._buffers.setdefault(run_id, []).append(sub_batch)
        observed = self._run_nozzles.setdefault(run_id, set())
        observed.update(sub_batch.nozzle_ids)
        self._run_sample_count[run_id] = (
            self._run_sample_count.get(run_id, 0) + sample_count
        )
        self._rule_versions.setdefault(run_id, int(rule_version))

    def flush_run(self, run_id: str, reason: str = REASON_EXPLICIT_FLUSH) -> PackedRun | None:
        """Force-close a buffered run; returns ``None`` when nothing is buffered."""
        if reason not in FLUSH_REASONS:
            raise ValueError(f"unknown flush reason: {reason}")
        if run_id not in self._buffers or not self._buffers[run_id]:
            return None
        return self._close_run(run_id, reason)

    def flush_aged_runs(self, watermark_ms: int) -> tuple[PackedRun, ...]:
        """Close every open run whose oldest buffered sample exceeds the age fence."""
        closed: list[PackedRun] = []
        for run_id in tuple(sorted(self._buffers.keys())):
            buffer = self._buffers.get(run_id, [])
            if not buffer:
                continue
            oldest_ts = min(sub.min_event_ts_ms for sub in buffer)
            if watermark_ms - oldest_ts >= self._policy.watermark_age_ms:
                closed.append(self._close_run(run_id, REASON_WATERMARK_AGE))
        return tuple(closed)

    def _close_run(self, run_id: str, reason: str) -> PackedRun:
        buffer = self._buffers.pop(run_id)
        nozzles = self._run_nozzles.pop(run_id, set())
        sample_count = self._run_sample_count.pop(run_id, 0)
        rule_version = self._rule_versions.pop(run_id, buffer[0].rule_version)

        merged_ring: dict[str, Any] = {}
        merged_nozzle: dict[tuple[str, str], dict[str, Any]] = {}
        for sub in buffer:
            for zone, state_payload in sub.ring_state_json.items():
                if zone not in merged_ring:
                    merged_ring[zone] = state_payload
                else:
                    merged_ring[zone] = _merge_state_payloads(
                        rule_version, merged_ring[zone], state_payload
                    )
            for entry in sub.nozzle_state_json:
                nozzle_id = str(entry["nozzle_id"])
                incoming_state = ring_state_from_dict(entry["state"])
                key = (nozzle_id, incoming_state.ring_zone)
                if key not in merged_nozzle:
                    merged_nozzle[key] = entry["state"]
                else:
                    merged_nozzle[key] = _merge_state_payloads(
                        rule_version, merged_nozzle[key], entry["state"]
                    )

        nozzle_states_payload = [
            {"nozzle_id": nozzle_id, "state": state}
            for (nozzle_id, _zone), state in sorted(merged_nozzle.items())
        ]
        return PackedRun(
            run_id=run_id,
            rule_version=rule_version,
            reason=reason,
            sub_batch_keys=tuple(sub.batch_key for sub in buffer),
            sample_count=sample_count,
            watermark_ms=max(sub.watermark_ms for sub in buffer),
            min_event_ts_ms=min(sub.min_event_ts_ms for sub in buffer),
            max_event_ts_ms=max(sub.max_event_ts_ms for sub in buffer),
            nozzle_ids=tuple(sorted(nozzles)),
            ring_states=merged_ring,
            nozzle_states=nozzle_states_payload,
        )

    def snapshot(self) -> dict[str, Any]:
        """Persist every open run's constant-size buffered sufficient statistics."""
        return {
            "policy": {
                "expected_nozzle_count": self._policy.expected_nozzle_count,
                "max_buffered_samples": self._policy.max_buffered_samples,
                "max_buffered_sub_batches": self._policy.max_buffered_sub_batches,
                "watermark_age_ms": self._policy.watermark_age_ms,
                "pack_strategy": self._policy.pack_strategy,
            },
            "runs": [
                {
                    "run_id": run_id,
                    "rule_version": self._rule_versions.get(run_id),
                    "nozzle_ids": sorted(self._run_nozzles.get(run_id, set())),
                    "sample_count": self._run_sample_count.get(run_id, 0),
                    "sub_batches": [sub.to_dict() for sub in self._buffers[run_id]],
                }
                for run_id in sorted(self._buffers.keys())
            ],
        }

    def restore(self, payload: dict[str, Any]) -> None:
        """Rebuild open-run buffers after a process restart."""
        self._buffers = {}
        self._run_nozzles = {}
        self._run_sample_count = {}
        self._rule_versions = {}
        policy_payload = payload.get("policy")
        if policy_payload:
            self._policy = PackingPolicy(
                expected_nozzle_count=int(policy_payload.get("expected_nozzle_count", 4)),
                max_buffered_samples=int(policy_payload.get("max_buffered_samples", 512)),
                max_buffered_sub_batches=int(policy_payload.get("max_buffered_sub_batches", 32)),
                watermark_age_ms=int(policy_payload.get("watermark_age_ms", 60_000)),
                pack_strategy=str(policy_payload.get("pack_strategy", "mixed_dynamic_nozzle")),
            )
        for run in payload.get("runs", []):
            run_id = str(run["run_id"])
            subs = [
                BufferedSubBatch(
                    batch_key=str(item["batch_key"]),
                    rule_version=int(item["rule_version"]),
                    sample_count=int(item["sample_count"]),
                    watermark_ms=int(item["watermark_ms"]),
                    min_event_ts_ms=int(
                        item.get(
                            "min_event_ts_ms", item["max_event_ts_ms"]
                        )
                    ),
                    max_event_ts_ms=int(item["max_event_ts_ms"]),
                    nozzle_ids=tuple(item.get("nozzle_ids", ())),
                    ring_state_json=dict(item["ring_state_json"]),
                    nozzle_state_json=list(item.get("nozzle_state_json", [])),
                )
                for item in run.get("sub_batches", [])
            ]
            self._buffers[run_id] = subs
            nozzles: set[str] = set()
            for sub in subs:
                nozzles.update(sub.nozzle_ids)
            self._run_nozzles[run_id] = nozzles
            self._run_sample_count[run_id] = int(run.get("sample_count", sum(s.sample_count for s in subs)))
            self._rule_versions[run_id] = int(run["rule_version"])

    def reset(self) -> None:
        """Drop all open-run buffers (rule-version isolation)."""
        self._buffers = {}
        self._run_nozzles = {}
        self._run_sample_count = {}
        self._rule_versions = {}
