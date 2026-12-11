"""Phase-2 tests: per-nozzle reduction, packing pipeline parity, and restart."""

from __future__ import annotations

import json
import os
import random
import tempfile
import threading
import unittest
from urllib.request import urlopen

from spray_milk_reduce.atomizer_run_feed import (
    FeedWindowPolicy,
    SpraySample,
    AtomizerFeedService,
    generate_synthetic_spray_samples,
)
from spray_milk_reduce.dairy_snap_wal import DairyRuleVersion
from spray_milk_reduce.http_api import SprayApiRouter, create_http_server
from spray_milk_reduce.mixed_dynamic_packing import (
    REASON_ALL_NOZZLES_REPORTED,
    REASON_WATERMARK_AGE,
    PackingPolicy,
)
from spray_milk_reduce.pipeline import SprayMilkPipeline
from spray_milk_reduce.powder_humid_norm import PowderHumidNormService
from spray_milk_reduce.tower_ring_reduce import TowerRingReduceService

_BASE_TS = 1_735_000_000_000


def _nozzle_partition(samples):
    grouped: dict[str, list[SpraySample]] = {}
    for sample in samples:
        grouped.setdefault(sample.nozzle_id, []).append(sample)
    return sorted(grouped.items())


class TestNozzleReduction(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = DairyRuleVersion(rule_version=1)
        self.norm = PowderHumidNormService()
        raw = generate_synthetic_spray_samples(
            count=36, enthalpy_offset=1_000_000_000.0, include_masked=False, seed=9911
        )
        self.samples = self.norm.normalize_batch("base", raw, self.rule).samples

    def test_nozzle_rollup_equals_ring_summary_exactly(self) -> None:
        reducer = TowerRingReduceService(rule_version=1)
        reducer.apply_streaming_shard("all", self.samples, self.rule)
        output = reducer.current_output()

        # Roll nozzle x ring states back up by ring and compare to ring state.
        rolled: dict[str, object] = {}
        for summary in output.nozzle_summaries:
            self.assertGreaterEqual(summary.count, 1)
        nozzle_dict = output.to_nozzle_dict()
        self.assertEqual(
            sorted(nozzle_dict.keys()), ["NZ-01", "NZ-02", "NZ-03", "NZ-04"]
        )
        for nozzle, rings in nozzle_dict.items():
            self.assertEqual(set(rings.keys()), {"upper", "middle", "lower"})
            for zone, payload in rings.items():
                self.assertEqual(payload["nozzle_id"], nozzle)
                self.assertEqual(payload["ring_zone"], zone)

        # Total sample counts across nozzle summaries match the ring totals.
        for zone in ("upper", "middle", "lower"):
            nozzle_total = sum(
                payload[zone]["count"] for payload in nozzle_dict.values()
            )
            self.assertEqual(
                nozzle_total, output.ring_summaries[zone].count
            )

    def test_mixed_report_matches_single_report_nozzle_moisture(self) -> None:
        # Single report: all samples in one shard.
        single = TowerRingReduceService(rule_version=1)
        single.apply_streaming_shard("single", self.samples, self.rule)

        # Mixed report: per-nozzle shards arriving independently.
        mixed = TowerRingReduceService(rule_version=1)
        by_nozzle: dict[str, list] = {}
        for sample in self.samples:
            by_nozzle.setdefault(sample.nozzle_id, []).append(sample)
        for nozzle, items in sorted(by_nozzle.items()):
            mixed.apply_streaming_shard(f"mixed-{nozzle}", items, self.rule)

        self.assertEqual(
            single.current_output().to_nozzle_dict(),
            mixed.current_output().to_nozzle_dict(),
        )

    def test_nozzle_state_snapshot_roundtrip(self) -> None:
        reducer = TowerRingReduceService(rule_version=1)
        reducer.apply_streaming_shard("all", self.samples, self.rule)
        snapshot = reducer.snapshot_streaming_state()
        rule_version, rings, nozzles = (
            TowerRingReduceService.streaming_state_from_dict(snapshot)
        )
        rebuilt = TowerRingReduceService(rule_version=1)
        rebuilt.restore_streaming_state(rule_version, rings, nozzles)
        self.assertEqual(
            rebuilt.current_output().to_nozzle_dict(),
            reducer.current_output().to_nozzle_dict(),
        )


class TestPackingPipelineParity(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PackingPolicy(
            expected_nozzle_count=4,
            max_buffered_samples=4096,
            watermark_age_ms=10**9,
        )
        self.samples = generate_synthetic_spray_samples(
            count=36, base_ts_ms=_BASE_TS, include_masked=True, seed=9911
        )
        self.watermark = _BASE_TS + 36 * 120 + 500
        # Canonical valid set: apply the same causal/mask fence the pipeline
        # applies internally, so split and full-batch feeds see identical rows.
        feed = AtomizerFeedService()
        policy = FeedWindowPolicy(watermark_ms=self.watermark)
        self.valid_samples = feed.filter_and_order(
            "canonical", self.samples, policy
        ).valid_samples
        self.partitions = _nozzle_partition(self.valid_samples)

    def _full_batch_run(self):
        pipe = SprayMilkPipeline(":memory:", packing_policy=self.policy)
        try:
            res = pipe.ingest_packing_sub_batch(
                "R", "full", self.samples, self.watermark
            )
            return res["flushed_run"]
        finally:
            pipe.close()

    def test_split_shuffled_and_full_produce_identical_temp_offsets(self) -> None:
        full = self._full_batch_run()
        partitions = self.partitions

        def feed(order):
            pipe = SprayMilkPipeline(":memory:", packing_policy=self.policy)
            try:
                last = None
                for idx in order:
                    nozzle, chunk = partitions[idx]
                    last = pipe.ingest_packing_sub_batch(
                        "R", f"sub-{nozzle}", chunk, self.watermark
                    )
                return last["flushed_run"]
            finally:
                pipe.close()

        split = feed(list(range(len(partitions))))
        shuffled_order = list(range(len(partitions)))
        random.Random(2026).shuffle(shuffled_order)
        shuffled = feed(shuffled_order)

        for result in (split, shuffled):
            self.assertEqual(result["reason"], REASON_ALL_NOZZLES_REPORTED)
            self.assertEqual(
                result["grad_step"]["ring_temp_offsets_c"],
                full["grad_step"]["ring_temp_offsets_c"],
            )
            self.assertEqual(result["ring_summaries"], full["ring_summaries"])
            self.assertEqual(result["sample_count"], full["sample_count"])
            # One logical run => exactly one gradient step regardless of split.
            self.assertEqual(result["grad_step"]["step_index"], 1)
            self.assertEqual(
                result["grad_step"]["micro_batches_merged"],
                full["grad_step"]["micro_batches_merged"],
            )

    def test_masked_samples_never_reach_nozzle_interface(self) -> None:
        pipe = SprayMilkPipeline(":memory:", packing_policy=self.policy)
        try:
            res = pipe.ingest_packing_sub_batch(
                "R", "masked", self.samples, self.watermark
            )
            self.assertEqual(res["valid_count"], 36)
            payload = pipe.get_nozzle_moisture()
            total = sum(
                ring["count"]
                for rings in payload["nozzles"].values()
                for ring in rings.values()
            )
            self.assertEqual(total, 36)
        finally:
            pipe.close()

    def test_restart_continuation_matches_full_batch(self) -> None:
        partitions = self.partitions
        full = self._full_batch_run()
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "packing.db")
            first = SprayMilkPipeline(db_path, packing_policy=self.policy)
            try:
                first.ingest_packing_sub_batch(
                    "R", f"sub-{partitions[0][0]}", partitions[0][1], self.watermark
                )
                first.ingest_packing_sub_batch(
                    "R", f"sub-{partitions[1][0]}", partitions[1][1], self.watermark
                )
                self.assertEqual(
                    first.get_packing_state()["open_runs"][0]["buffered_sub_batches"],
                    2,
                )
            finally:
                first.close()

            resumed = SprayMilkPipeline(db_path, packing_policy=self.policy)
            try:
                info = resumed.recover_packing_state()
                self.assertEqual(info["recovered_open_runs"], 1)
                self.assertEqual(info["replayed_buffered_sub_batches"], 2)
                last = None
                for nozzle, chunk in partitions[2:]:
                    last = resumed.ingest_packing_sub_batch(
                        "R", f"sub-{nozzle}", chunk, self.watermark
                    )
                restarted = last["flushed_run"]
                self.assertEqual(
                    restarted["grad_step"]["ring_temp_offsets_c"],
                    full["grad_step"]["ring_temp_offsets_c"],
                )
                self.assertEqual(
                    restarted["ring_summaries"], full["ring_summaries"]
                )
            finally:
                resumed.close()

    def test_watermark_sweep_closes_slow_nozzle_run(self) -> None:
        policy = PackingPolicy(
            expected_nozzle_count=9, watermark_age_ms=5_000
        )
        pipe = SprayMilkPipeline(":memory:", packing_policy=policy)
        try:
            partitions = self.partitions
            res = pipe.ingest_packing_sub_batch(
                "SLOW", "b1", partitions[0][1], self.watermark
            )
            self.assertFalse(res["packing_decision"]["flushed"])
            sweep = pipe.sweep_aged_packing_runs(self.watermark + 10_000)
            self.assertEqual(sweep["closed_run_count"], 1)
            self.assertEqual(
                sweep["closed_runs"][0]["reason"], REASON_WATERMARK_AGE
            )
        finally:
            pipe.close()

    def test_idempotent_sub_batch_does_not_double_count(self) -> None:
        pipe = SprayMilkPipeline(":memory:", packing_policy=self.policy)
        try:
            partitions = self.partitions
            first = pipe.ingest_packing_sub_batch(
                "R", "b1", partitions[0][1], self.watermark
            )
            replay = pipe.ingest_packing_sub_batch(
                "R", "b1", partitions[0][1], self.watermark
            )
            self.assertFalse(first["idempotent_replay"])
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(pipe.store.count_packing_buffers(), 1)
        finally:
            pipe.close()

    def test_rule_switch_isolates_packing_buffers_and_accumulators(self) -> None:
        pipe = SprayMilkPipeline(":memory:", packing_policy=self.policy)
        try:
            partitions = self.partitions
            pipe.ingest_packing_sub_batch(
                "R", "b1", partitions[0][1], self.watermark
            )
            self.assertEqual(pipe.store.count_packing_buffers(), 1)
            rule_v2 = DairyRuleVersion(
                rule_version=2, formula_code="SMP-26", grad_decay=0.85
            )
            pipe.register_rule(rule_v2, activate=True)
            self.assertEqual(pipe.get_packing_state()["open_runs"], [])
            self.assertEqual(
                pipe.get_packing_state()["temp_control_state"]["rule_version"], 2
            )
            # Version switch isolates and removes stale buffered sub-batch rows.
            self.assertEqual(pipe.store.count_packing_buffers(), 0)
        finally:
            pipe.close()


class TestPackingHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = SprayMilkPipeline(
            ":memory:",
            packing_policy=PackingPolicy(
                expected_nozzle_count=4, watermark_age_ms=10**9
            ),
        )
        self.router = SprayApiRouter(self.pipeline)
        self.samples = generate_synthetic_spray_samples(
            count=24, base_ts_ms=_BASE_TS, include_masked=True, seed=9911
        )
        self.watermark = _BASE_TS + 24 * 120 + 500
        feed = AtomizerFeedService()
        self.valid_samples = feed.filter_and_order(
            "canonical-http",
            self.samples,
            FeedWindowPolicy(watermark_ms=self.watermark),
        ).valid_samples

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_packing_runs_nozzle_and_state_endpoints(self) -> None:
        partitions = _nozzle_partition(self.valid_samples)
        last_status = None
        for nozzle, chunk in partitions:
            req = {
                "run_id": "http-run",
                "batch_key": f"sub-{nozzle}",
                "watermark_ms": self.watermark,
                "expected_rule_version": 1,
                "samples": [s.to_dict() for s in chunk],
            }
            last_status, body = self.router.dispatch(
                "POST",
                "/api/v1/spray/packing/runs",
                json.dumps(req).encode(),
            )
        self.assertEqual(last_status, 200)
        self.assertTrue(body["packing_decision"]["flushed"])
        self.assertIn("flushed_run", body)
        self.assertEqual(
            body["flushed_run"]["reason"], REASON_ALL_NOZZLES_REPORTED
        )

        st, nozzle_body = self.router.dispatch("GET", "/api/v1/spray/nozzles")
        self.assertEqual(st, 200)
        self.assertEqual(
            sorted(nozzle_body["nozzles"].keys()),
            ["NZ-01", "NZ-02", "NZ-03", "NZ-04"],
        )

        st, state = self.router.dispatch("GET", "/api/v1/spray/packing/state")
        self.assertEqual(st, 200)
        self.assertIn("packing_policy", state)
        self.assertEqual(state["open_runs"], [])
        self.assertEqual(len(state["packing_run_audit"]), 1)

    def test_packing_validation_and_conflict(self) -> None:
        st, body = self.router.dispatch(
            "POST", "/api/v1/spray/packing/runs", b"{}"
        )
        self.assertEqual(st, 400)

        req = {
            "run_id": "X",
            "batch_key": "b",
            "watermark_ms": self.watermark,
            "expected_rule_version": 99,
            "samples": [],
        }
        st, body = self.router.dispatch(
            "POST",
            "/api/v1/spray/packing/runs",
            json.dumps(req).encode(),
        )
        self.assertEqual(st, 409)
        self.assertEqual(body["error"], "version_conflict")

        st, body = self.router.dispatch(
            "POST",
            "/api/v1/spray/packing/flush",
            json.dumps({"run_id": "never-buffered"}).encode(),
        )
        self.assertEqual(st, 200)
        self.assertFalse(body["flushed"])

    def test_routes_list_includes_phase2_endpoints(self) -> None:
        st, body = self.router.dispatch("GET", "/routes")
        self.assertEqual(st, 200)
        paths = {item["path"] for item in body["routes"]}
        self.assertIn("/api/v1/spray/packing/runs", paths)
        self.assertIn("/api/v1/spray/nozzles", paths)

    def test_socket_smoke_for_nozzle_endpoint(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            with urlopen(
                f"http://127.0.0.1:{port}/api/v1/spray/nozzles", timeout=2.0
            ) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode())
                self.assertIn("nozzles", payload)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
