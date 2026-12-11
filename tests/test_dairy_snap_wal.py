"""Dedicated unit tests for dairy_snap_wal."""

from __future__ import annotations

import os
import tempfile
import unittest

from spray_milk_reduce.dairy_snap_wal import (
    DairyRuleVersion,
    DairySnapWalStore,
    VersionConflictError,
)


class TestDairySnapWal(unittest.TestCase):
    def setUp(self) -> None:
        self.store = DairySnapWalStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_default_active_rule_bootstrapped(self) -> None:
        rule = self.store.get_active_rule()
        self.assertEqual(rule.rule_version, 1)
        self.assertEqual(rule.formula_code, "WMP-26")

    def test_idempotent_batch_key_deduplicates_commit(self) -> None:
        summary = {"rule_version": 1, "total_valid_count": 6}
        first = self.store.commit_ring_batch("batch-001", 1, 6, 1000, summary)
        replay = self.store.commit_ring_batch("batch-001", 1, 6, 1000, summary)
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(first.digest, replay.digest)
        self.assertEqual(len(self.store.list_commits()), 1)

    def test_optimistic_lock_rejects_stale_rule_version(self) -> None:
        v2 = DairyRuleVersion(rule_version=2, formula_code="SMP-26", grad_decay=0.85)
        self.store.register_rule_version(v2, activate=True)
        with self.assertRaises(VersionConflictError) as ctx:
            self.store.commit_ring_batch("stale-batch", 1, 4, 2000, {"total": 4})
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.active_version, 2)

    def test_activate_and_rollback_rule_version(self) -> None:
        v2 = DairyRuleVersion(rule_version=2, formula_code="INF-26", target_moisture_pct=2.9)
        self.store.register_rule_version(v2, activate=True)
        self.assertEqual(self.store.get_active_rule().rule_version, 2)

        rolled = self.store.activate_rule_version(1)
        self.assertEqual(rolled.rule_version, 1)
        self.assertEqual(self.store.get_active_rule().formula_code, "WMP-26")

        with self.assertRaises(KeyError):
            self.store.activate_rule_version(999)

    def test_mark_batch_retracted_is_single_transition(self) -> None:
        self.store.commit_ring_batch("ret-01", 1, 9, 3000, {"ok": True})
        self.assertTrue(self.store.mark_batch_retracted("ret-01"))
        self.assertFalse(self.store.mark_batch_retracted("ret-01"))
        commits = self.store.list_commits()
        self.assertTrue(commits[0].retracted)

    def test_latest_snapshot_scoped_by_rule_version(self) -> None:
        self.store.commit_ring_batch("v1-b1", 1, 3, 1000, {"v": 1})
        self.store.register_rule_version(DairyRuleVersion(rule_version=2), activate=True)
        self.store.commit_ring_batch("v2-b1", 2, 5, 2000, {"v": 2})

        snap_v1 = self.store.get_latest_snapshot(rule_version=1)
        snap_v2 = self.store.get_latest_snapshot(rule_version=2)
        self.assertIsNotNone(snap_v1)
        self.assertIsNotNone(snap_v2)
        self.assertEqual(snap_v1.batch_key, "v1-b1")
        self.assertEqual(snap_v2.batch_key, "v2-b1")

    def test_file_backed_wal_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "dairy_wal.db")
            s1 = DairySnapWalStore(db_file)
            s1.commit_ring_batch("disk-01", 1, 8, 5000, {"rings": 3})
            s1.close()

            s2 = DairySnapWalStore(db_file)
            try:
                commits = s2.list_commits()
                self.assertEqual(len(commits), 1)
                self.assertEqual(commits[0].batch_key, "disk-01")
            finally:
                s2.close()


if __name__ == "__main__":
    unittest.main()
