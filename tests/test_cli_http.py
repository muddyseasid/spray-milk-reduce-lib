"""CLI and HTTP API tests for spray_milk_reduce."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from spray_milk_reduce.atomizer_run_feed import generate_synthetic_spray_samples
from spray_milk_reduce.cli import main as cli_main
from spray_milk_reduce.http_api import SprayApiRouter, create_http_server
from spray_milk_reduce.pipeline import SprayMilkPipeline


class TestCliAndHttp(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = SprayMilkPipeline(":memory:")
        self.router = SprayApiRouter(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_cli_demo_returns_structured_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo", "--items", "24"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "demo")
        self.assertTrue(payload["five_way_parity_passed"])
        self.assertLessEqual(payload["batch_parity_max_delta"], 1e-12)

    def test_cli_bench_and_fault_replay(self) -> None:
        buf_b = io.StringIO()
        with redirect_stdout(buf_b):
            code_b = cli_main(["bench", "--items", "120", "--batches", "3"])
        self.assertEqual(code_b, 0)
        bench_data = json.loads(buf_b.getvalue())
        self.assertTrue(bench_data["linear_memory_ok"])

        buf_f = io.StringIO()
        with redirect_stdout(buf_f):
            code_f = cli_main(["fault-replay", "--items", "24"])
        self.assertEqual(code_f, 0)
        fault_data = json.loads(buf_f.getvalue())
        self.assertTrue(fault_data["passed"])

    def test_http_healthz_routes_and_not_found(self) -> None:
        st_h, body_h = self.router.dispatch("GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["active_rule_version"], 1)

        st_r, body_r = self.router.dispatch("GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {item["path"] for item in body_r["routes"]}
        self.assertIn("/api/v1/spray/runs", paths)
        self.assertIn("/api/v1/spray/rollback", paths)

        st_404, body_404 = self.router.dispatch("GET", "/api/v1/spray/unknown")
        self.assertEqual(st_404, 404)
        self.assertEqual(body_404["error"], "route_not_found")

    def test_http_runs_state_and_audit_flow(self) -> None:
        base_ts = 1_735_000_000_000
        samples = generate_synthetic_spray_samples(
            count=15, base_ts_ms=base_ts, include_masked=True, seed=9911
        )
        req = {
            "batch_key": "http-run-01",
            "watermark_ms": base_ts + 15 * 120 + 500,
            "expected_rule_version": 1,
            "samples": [s.to_dict() for s in samples],
        }
        st, body = self.router.dispatch("POST", "/api/v1/spray/runs", json.dumps(req).encode())
        self.assertEqual(st, 200)
        self.assertFalse(body["idempotent_replay"])
        self.assertEqual(body["valid_count"], 15)

        # Idempotent replay on identical batch_key
        st_rep, body_rep = self.router.dispatch(
            "POST", "/api/v1/spray/runs", json.dumps(req).encode()
        )
        self.assertEqual(st_rep, 200)
        self.assertTrue(body_rep["idempotent_replay"])

        st_s, state = self.router.dispatch("GET", "/api/v1/spray/state")
        self.assertEqual(st_s, 200)
        self.assertEqual(state["tower_reduction"]["total_valid_count"], 15)

        st_a, audit = self.router.dispatch("GET", "/api/v1/spray/audit?limit=5")
        self.assertEqual(st_a, 200)
        self.assertEqual(audit["commit_count"], 1)
        self.assertEqual(audit["idempotent_replay_count"], 1)

    def test_http_rollback_and_version_conflict_409(self) -> None:
        reg_req = {
            "register_rule": {
                "rule_version": 2,
                "formula_code": "SMP-26",
                "target_moisture_pct": 3.05,
                "grad_decay": 0.85,
            }
        }
        st_reg, body_reg = self.router.dispatch(
            "POST", "/api/v1/spray/rollback", json.dumps(reg_req).encode()
        )
        self.assertEqual(st_reg, 200)
        self.assertEqual(body_reg["active_rule"]["rule_version"], 2)

        # Stale expected_rule_version=1 must return 409 Conflict
        stale_run = {
            "batch_key": "stale-http-run",
            "watermark_ms": 1_735_000_010_000,
            "expected_rule_version": 1,
            "samples": [],
        }
        st_409, body_409 = self.router.dispatch(
            "POST", "/api/v1/spray/runs", json.dumps(stale_run).encode()
        )
        self.assertEqual(st_409, 409)
        self.assertEqual(body_409["error"], "version_conflict")

        # Rollback back to rule v1
        rb_req = {"target_rule_version": 1}
        st_rb, body_rb = self.router.dispatch(
            "POST", "/api/v1/spray/rollback", json.dumps(rb_req).encode()
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(body_rb["active_rule"]["rule_version"], 1)

    def test_http_bad_requests_return_400_and_unknown_rollback_404(self) -> None:
        st_bad, _ = self.router.dispatch("POST", "/api/v1/spray/runs", b"{not-json")
        self.assertEqual(st_bad, 400)

        st_nf, _ = self.router.dispatch(
            "POST", "/api/v1/spray/rollback", json.dumps({"target_rule_version": 99}).encode()
        )
        self.assertEqual(st_nf, 404)

    def test_ephemeral_socket_healthz_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
