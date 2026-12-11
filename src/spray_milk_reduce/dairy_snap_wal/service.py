"""SQLite WAL calibration rule, commit, and snapshot persistence service."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from typing import Any, Sequence

from .contracts import (
    DairyRuleVersion,
    RingCommitRecord,
    TowerSnapshotRecord,
    VersionConflictError,
    WalCommitResult,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS dairy_rules ("
    "rule_version INTEGER PRIMARY KEY, formula_code TEXT NOT NULL, "
    "target_moisture_pct REAL NOT NULL, enthalpy_baseline_kj REAL NOT NULL, "
    "moisture_scale REAL NOT NULL, grad_decay REAL NOT NULL, "
    "max_grad_norm REAL NOT NULL, scorch_threshold REAL NOT NULL, "
    "mode TEXT NOT NULL DEFAULT 'active', is_active INTEGER NOT NULL DEFAULT 0, "
    "created_at_ms INTEGER NOT NULL);",
    "CREATE TABLE IF NOT EXISTS ring_commits ("
    "batch_key TEXT PRIMARY KEY, rule_version INTEGER NOT NULL, "
    "sample_count INTEGER NOT NULL, payload_digest TEXT NOT NULL, "
    "watermark_ms INTEGER NOT NULL, retracted INTEGER NOT NULL DEFAULT 0, "
    "committed_at_ms INTEGER NOT NULL);",
    "CREATE TABLE IF NOT EXISTS tower_snapshots ("
    "snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, "
    "rule_version INTEGER NOT NULL, digest TEXT NOT NULL, "
    "ring_summary_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);",
    # Phase 2 durability: open mixed-packing runs buffered as constant-size stats.
    "CREATE TABLE IF NOT EXISTS packing_buffers ("
    "run_id TEXT NOT NULL, batch_key TEXT NOT NULL, rule_version INTEGER NOT NULL, "
    "sample_count INTEGER NOT NULL, watermark_ms INTEGER NOT NULL, "
    "min_event_ts_ms INTEGER NOT NULL DEFAULT 0, "
    "max_event_ts_ms INTEGER NOT NULL, state_json TEXT NOT NULL, "
    "created_at_ms INTEGER NOT NULL, PRIMARY KEY (run_id, batch_key));",
    # Phase 2 durability: streaming accumulator + gradient checkpoints per rule.
    "CREATE TABLE IF NOT EXISTS control_checkpoints ("
    "rule_version INTEGER PRIMARY KEY, reducer_state_json TEXT NOT NULL, "
    "grad_state_json TEXT NOT NULL, packer_state_json TEXT NOT NULL, "
    "updated_at_ms INTEGER NOT NULL);",
    # Phase 2 audit: closed logical packing runs and their flush rationale.
    # A run_id can be reopened after a flush, so run_id is a non-unique logical
    # key; each closed run instance gets its own monotonically increasing row.
    "CREATE TABLE IF NOT EXISTS packing_runs ("
    "run_seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, "
    "rule_version INTEGER NOT NULL, flush_reason TEXT NOT NULL, "
    "sub_batch_count INTEGER NOT NULL, sample_count INTEGER NOT NULL, "
    "watermark_ms INTEGER NOT NULL, nozzle_ids_json TEXT NOT NULL, "
    "created_at_ms INTEGER NOT NULL);",
    # Phase 2: monotonic per-run open/close epoch for run_id reuse.
    "CREATE TABLE IF NOT EXISTS packing_run_sequences ("
    "run_id TEXT PRIMARY KEY, run_epoch INTEGER NOT NULL);",
)


def _now_ms() -> int:
    return int(time.time() * 1000)


class DairySnapWalStore:
    """SQLite WAL store with BEGIN IMMEDIATE optimistic version locking."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                for stmt in _SCHEMA_SQL:
                    self._conn.execute(stmt)
                row = self._conn.execute("SELECT COUNT(*) AS cnt FROM dairy_rules;").fetchone()
                if row["cnt"] == 0:
                    self._insert_rule_locked(DairyRuleVersion(rule_version=1), is_active=True)
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def _insert_rule_locked(self, rule: DairyRuleVersion, is_active: bool) -> None:
        if is_active:
            self._conn.execute("UPDATE dairy_rules SET is_active = 0;")
        self._conn.execute(
            "INSERT INTO dairy_rules (rule_version, formula_code, target_moisture_pct, "
            "enthalpy_baseline_kj, moisture_scale, grad_decay, max_grad_norm, "
            "scorch_threshold, mode, is_active, created_at_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
            (
                rule.rule_version, rule.formula_code, rule.target_moisture_pct,
                rule.enthalpy_baseline_kj, rule.moisture_scale, rule.grad_decay,
                rule.max_grad_norm, rule.scorch_threshold, rule.mode,
                1 if is_active else 0, _now_ms(),
            ),
        )

    def _row_to_rule(self, row: sqlite3.Row) -> DairyRuleVersion:
        return DairyRuleVersion(
            rule_version=int(row["rule_version"]),
            formula_code=str(row["formula_code"]),
            target_moisture_pct=float(row["target_moisture_pct"]),
            enthalpy_baseline_kj=float(row["enthalpy_baseline_kj"]),
            moisture_scale=float(row["moisture_scale"]),
            grad_decay=float(row["grad_decay"]),
            max_grad_norm=float(row["max_grad_norm"]),
            scorch_threshold=float(row["scorch_threshold"]),
            mode=str(row["mode"]),
        )

    def get_active_rule(self) -> DairyRuleVersion:
        """Fetch the currently active dairy calibration rule."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM dairy_rules WHERE is_active = 1 LIMIT 1;"
            ).fetchone()
            if row is None:
                raise RuntimeError("No active dairy rule registered in WAL store")
            return self._row_to_rule(row)

    def register_rule_version(
        self, rule: DairyRuleVersion, activate: bool = True
    ) -> DairyRuleVersion:
        """Persist a new calibration rule version and optionally activate it."""
        if rule.moisture_scale <= 0.0 or rule.max_grad_norm <= 0.0:
            raise ValueError("moisture_scale and max_grad_norm must be positive")
        if not (0.0 < rule.grad_decay <= 1.0):
            raise ValueError("grad_decay must be in (0, 1]")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._insert_rule_locked(rule, is_active=activate)
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
        return self.get_active_rule() if activate else rule

    def activate_rule_version(self, target_version: int) -> DairyRuleVersion:
        """Switch or roll back the active rule version inside an IMMEDIATE tx."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT * FROM dairy_rules WHERE rule_version = ?;", (target_version,)
                ).fetchone()
                if row is None:
                    raise KeyError(f"Unknown rule_version: {target_version}")
                self._conn.execute("UPDATE dairy_rules SET is_active = 0;")
                self._conn.execute(
                    "UPDATE dairy_rules SET is_active = 1 WHERE rule_version = ?;",
                    (target_version,),
                )
                self._conn.execute("COMMIT;")
                return self._row_to_rule(row)
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def commit_ring_batch(
        self,
        batch_key: str,
        expected_rule_version: int,
        sample_count: int,
        watermark_ms: int,
        ring_summary: dict[str, Any],
    ) -> WalCommitResult:
        """Idempotently commit a batch snapshot with optimistic rule-version check."""
        canonical_json = json.dumps(ring_summary, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(
            f"{batch_key}|v{expected_rule_version}|{canonical_json}".encode("utf-8")
        ).hexdigest()[:24]

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM ring_commits WHERE batch_key = ?;", (batch_key,)
                ).fetchone()
                if existing is not None:
                    snap = self._conn.execute(
                        "SELECT snapshot_id FROM tower_snapshots WHERE batch_key = ? "
                        "ORDER BY snapshot_id DESC LIMIT 1;",
                        (batch_key,),
                    ).fetchone()
                    self._conn.execute("COMMIT;")
                    return WalCommitResult(
                        batch_key=batch_key,
                        rule_version=int(existing["rule_version"]),
                        digest=str(existing["payload_digest"]),
                        idempotent_replay=True,
                        snapshot_id=int(snap["snapshot_id"]) if snap else 0,
                    )

                active_row = self._conn.execute(
                    "SELECT rule_version FROM dairy_rules WHERE is_active = 1 LIMIT 1;"
                ).fetchone()
                active_ver = int(active_row["rule_version"]) if active_row else -1
                if active_ver != expected_rule_version:
                    self._conn.execute("ROLLBACK;")
                    raise VersionConflictError(expected_rule_version, active_ver)

                now_ms = _now_ms()
                self._conn.execute(
                    "INSERT INTO ring_commits (batch_key, rule_version, sample_count, "
                    "payload_digest, watermark_ms, retracted, committed_at_ms) "
                    "VALUES (?, ?, ?, ?, ?, 0, ?);",
                    (batch_key, active_ver, sample_count, digest, watermark_ms, now_ms),
                )
                cursor = self._conn.execute(
                    "INSERT INTO tower_snapshots (batch_key, rule_version, digest, "
                    "ring_summary_json, created_at_ms) VALUES (?, ?, ?, ?, ?);",
                    (batch_key, active_ver, digest, canonical_json, now_ms),
                )
                self._conn.execute("COMMIT;")
                return WalCommitResult(
                    batch_key=batch_key,
                    rule_version=active_ver,
                    digest=digest,
                    idempotent_replay=False,
                    snapshot_id=int(cursor.lastrowid),
                )
            except VersionConflictError:
                raise
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def mark_batch_retracted(self, batch_key: str) -> bool:
        """Mark a previously committed shard batch as retracted."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = self._conn.execute(
                    "UPDATE ring_commits SET retracted = 1 WHERE batch_key = ? AND retracted = 0;",
                    (batch_key,),
                )
                self._conn.execute("COMMIT;")
                return cur.rowcount > 0
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def list_commits(self, limit: int = 20) -> list[RingCommitRecord]:
        """Return recent commit audit records in reverse chronological order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM ring_commits ORDER BY committed_at_ms DESC, rowid DESC LIMIT ?;",
                (limit,),
            ).fetchall()
            return [
                RingCommitRecord(
                    batch_key=str(r["batch_key"]),
                    rule_version=int(r["rule_version"]),
                    sample_count=int(r["sample_count"]),
                    payload_digest=str(r["payload_digest"]),
                    watermark_ms=int(r["watermark_ms"]),
                    retracted=bool(r["retracted"]),
                    committed_at_ms=int(r["committed_at_ms"]),
                )
                for r in rows
            ]

    def get_latest_snapshot(self, rule_version: int | None = None) -> TowerSnapshotRecord | None:
        """Fetch latest persisted snapshot, optionally scoped by rule version."""
        with self._lock:
            if rule_version is None:
                row = self._conn.execute(
                    "SELECT * FROM tower_snapshots ORDER BY snapshot_id DESC LIMIT 1;"
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM tower_snapshots WHERE rule_version = ? "
                    "ORDER BY snapshot_id DESC LIMIT 1;",
                    (rule_version,),
                ).fetchone()
            if row is None:
                return None
            return TowerSnapshotRecord(
                snapshot_id=int(row["snapshot_id"]),
                batch_key=str(row["batch_key"]),
                rule_version=int(row["rule_version"]),
                digest=str(row["digest"]),
                ring_summary=json.loads(str(row["ring_summary_json"])),
                created_at_ms=int(row["created_at_ms"]),
            )

    # ------------------------------------------------------------------
    # Phase 2: mixed dynamic packing durability and restart checkpoints.
    # ------------------------------------------------------------------

    def buffer_packing_sub_batch(
        self,
        run_id: str,
        batch_key: str,
        rule_version: int,
        sample_count: int,
        watermark_ms: int,
        min_event_ts_ms: int,
        max_event_ts_ms: int,
        state: dict[str, Any],
    ) -> bool:
        """Persist one buffered sub-batch; idempotent on (run_id, batch_key)."""
        state_json = json.dumps(state, sort_keys=True, separators=(",", ":"))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    "SELECT 1 FROM packing_buffers WHERE run_id = ? AND batch_key = ?;",
                    (run_id, batch_key),
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT;")
                    return False
                self._conn.execute(
                    "INSERT INTO packing_buffers (run_id, batch_key, rule_version, "
                    "sample_count, watermark_ms, min_event_ts_ms, max_event_ts_ms, "
                    "state_json, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);",
                    (
                        run_id, batch_key, rule_version, sample_count, watermark_ms,
                        min_event_ts_ms, max_event_ts_ms, state_json, _now_ms(),
                    ),
                )
                self._conn.execute("COMMIT;")
                return True
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def load_packing_buffers(self) -> list[dict[str, Any]]:
        """Load all open packing-run sub-batches for restart recovery."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM packing_buffers ORDER BY run_id, rowid ASC;"
            ).fetchall()
            return [
                {
                    "run_id": str(r["run_id"]),
                    "batch_key": str(r["batch_key"]),
                    "rule_version": int(r["rule_version"]),
                    "sample_count": int(r["sample_count"]),
                    "watermark_ms": int(r["watermark_ms"]),
                    "min_event_ts_ms": int(
                        r["min_event_ts_ms"] if "min_event_ts_ms" in r.keys()
                        else r["max_event_ts_ms"]
                    ),
                    "max_event_ts_ms": int(r["max_event_ts_ms"]),
                    "state": json.loads(str(r["state_json"])),
                }
                for r in rows
            ]

    def has_buffered_sub_batch(self, run_id: str, batch_key: str) -> bool:
        """O(1) indexed idempotency probe for one buffered sub-batch."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM packing_buffers WHERE run_id = ? AND batch_key = ? LIMIT 1;",
                (run_id, batch_key),
            ).fetchone()
            return row is not None

    def count_packing_buffers(self) -> int:
        """Return the number of currently buffered sub-batch rows."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM packing_buffers;"
            ).fetchone()
            return int(row["cnt"])

    def clear_packing_run(self, run_id: str) -> int:
        """Delete buffered sub-batch rows once a logical run has been flushed."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = self._conn.execute(
                    "DELETE FROM packing_buffers WHERE run_id = ?;", (run_id,)
                )
                removed = cur.rowcount
                self._conn.execute("COMMIT;")
                return removed
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def clear_packing_buffers_for_rule(self, rule_version: int) -> int:
        """Drop all open packing buffers bound to a superseded rule version."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = self._conn.execute(
                    "DELETE FROM packing_buffers WHERE rule_version = ?;",
                    (rule_version,),
                )
                removed = cur.rowcount
                self._conn.execute("COMMIT;")
                return removed
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def save_control_checkpoint(
        self,
        rule_version: int,
        reducer_state: dict[str, Any],
        grad_state: dict[str, Any],
        packer_state: dict[str, Any],
    ) -> None:
        """Upsert the full streaming control checkpoint for one rule version."""
        reducer_json = json.dumps(reducer_state, sort_keys=True, separators=(",", ":"))
        grad_json = json.dumps(grad_state, sort_keys=True, separators=(",", ":"))
        packer_json = json.dumps(packer_state, sort_keys=True, separators=(",", ":"))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    "INSERT INTO control_checkpoints (rule_version, reducer_state_json, "
                    "grad_state_json, packer_state_json, updated_at_ms) "
                    "VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(rule_version) DO UPDATE SET "
                    "reducer_state_json = excluded.reducer_state_json, "
                    "grad_state_json = excluded.grad_state_json, "
                    "packer_state_json = excluded.packer_state_json, "
                    "updated_at_ms = excluded.updated_at_ms;",
                    (rule_version, reducer_json, grad_json, packer_json, _now_ms()),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def load_control_checkpoint(self, rule_version: int) -> dict[str, Any] | None:
        """Fetch the persisted control checkpoint for a rule version, if any."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM control_checkpoints WHERE rule_version = ?;",
                (rule_version,),
            ).fetchone()
            if row is None:
                return None
            return {
                "rule_version": int(row["rule_version"]),
                "reducer_state": json.loads(str(row["reducer_state_json"])),
                "grad_state": json.loads(str(row["grad_state_json"])),
                "packer_state": json.loads(str(row["packer_state_json"])),
            }

    def next_packing_run_epoch(self, run_id: str) -> int:
        """Atomically advance and return the open/close epoch for a logical run."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT run_epoch FROM packing_run_sequences WHERE run_id = ?;",
                    (run_id,),
                ).fetchone()
                epoch = 1 if row is None else int(row["run_epoch"]) + 1
                self._conn.execute(
                    "INSERT INTO packing_run_sequences (run_id, run_epoch) VALUES (?, ?) "
                    "ON CONFLICT(run_id) DO UPDATE SET run_epoch = excluded.run_epoch;",
                    (run_id, epoch),
                )
                self._conn.execute("COMMIT;")
                return epoch
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def record_packing_run(
        self,
        run_id: str,
        rule_version: int,
        flush_reason: str,
        sub_batch_count: int,
        sample_count: int,
        watermark_ms: int,
        nozzle_ids: Sequence[str],
        run_epoch: int,
    ) -> None:
        """Append a closed packing run instance to the durable audit trail."""
        nozzle_json = json.dumps(sorted(nozzle_ids), separators=(",", ":"))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    "INSERT INTO packing_runs (run_id, rule_version, flush_reason, "
                    "sub_batch_count, sample_count, watermark_ms, nozzle_ids_json, created_at_ms) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
                    (
                        run_id, rule_version, flush_reason, sub_batch_count, sample_count,
                        watermark_ms, nozzle_json, _now_ms(),
                    ),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def list_packing_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent closed packing-run audit records."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM packing_runs ORDER BY run_seq DESC LIMIT ?;", (limit,)
            ).fetchall()
            return [
                {
                    "run_id": str(r["run_id"]),
                    "rule_version": int(r["rule_version"]),
                    "flush_reason": str(r["flush_reason"]),
                    "sub_batch_count": int(r["sub_batch_count"]),
                    "sample_count": int(r["sample_count"]),
                    "watermark_ms": int(r["watermark_ms"]),
                    "nozzle_ids": json.loads(str(r["nozzle_ids_json"])),
                    "created_at_ms": int(r["created_at_ms"]),
                }
                for r in rows
            ]

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
