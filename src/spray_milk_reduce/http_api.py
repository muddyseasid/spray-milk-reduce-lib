"""Pure stdlib HTTP router and ThreadingHTTPServer for spray_milk_reduce."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from spray_milk_reduce.atomizer_run_feed.contracts import SpraySample
from spray_milk_reduce.dairy_snap_wal.contracts import (
    DairyRuleVersion,
    VersionConflictError,
)
from spray_milk_reduce.pipeline import SprayMilkPipeline

ROUTES_SPEC: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and active rule version"},
    {"method": "GET", "path": "/routes", "description": "List registered HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/spray/runs", "description": "Ingest and align a tower sample batch"},
    {"method": "GET", "path": "/api/v1/spray/state", "description": "Query active rule, ring stats, grad, and drift"},
    {"method": "GET", "path": "/api/v1/spray/audit", "description": "Query WAL commits, replays, and retractions"},
    {"method": "POST", "path": "/api/v1/spray/rollback", "description": "Switch or roll back active calibration rule"},
)


class SprayApiRouter:
    """Framework-free JSON request dispatcher testable without network sockets."""

    def __init__(self, pipeline: SprayMilkPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            rule = self._pipeline.active_rule()
            audit = self._pipeline.get_audit(limit=5)
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "spray_milk_reduce",
                "active_rule_version": rule.rule_version,
                "formula_code": rule.formula_code,
                "commit_count": audit["commit_count"],
            }

        if upper_method == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTES_SPEC)}

        if upper_method == "GET" and path == "/api/v1/spray/state":
            return HTTPStatus.OK, self._pipeline.get_state()

        if upper_method == "GET" and path == "/api/v1/spray/audit":
            raw_limit = query.get("limit", ["20"])[0]
            try:
                limit = max(1, min(200, int(raw_limit)))
            except ValueError:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid limit query parameter"}
            return HTTPStatus.OK, self._pipeline.get_audit(limit=limit)

        if upper_method == "POST" and path == "/api/v1/spray/runs":
            return self._handle_post_runs(body)

        if upper_method == "POST" and path == "/api/v1/spray/rollback":
            return self._handle_post_rollback(body)

        return HTTPStatus.NOT_FOUND, {
            "error": "route_not_found",
            "method": upper_method,
            "path": path,
        }

    def _parse_json_body(self, body: bytes) -> tuple[dict[str, Any] | None, str | None]:
        if not body:
            return None, "empty request body"
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, f"invalid json payload: {exc}"
        if not isinstance(payload, dict):
            return None, "json body must be an object"
        return payload, None

    def _handle_post_runs(self, body: bytes) -> tuple[int, dict[str, Any]]:
        payload, err = self._parse_json_body(body)
        if err or payload is None:
            return HTTPStatus.BAD_REQUEST, {"error": err}
        batch_key = str(payload.get("batch_key", "")).strip()
        raw_samples = payload.get("samples")
        if not batch_key or not isinstance(raw_samples, list):
            return HTTPStatus.BAD_REQUEST, {
                "error": "batch_key (non-empty str) and samples (list) are required"
            }
        try:
            samples = [SpraySample.from_dict(item) for item in raw_samples]
            watermark_ms = int(
                payload.get(
                    "watermark_ms",
                    max((s.event_ts_ms for s in samples), default=0),
                )
            )
            expected_ver = payload.get("expected_rule_version")
            expected_int = int(expected_ver) if expected_ver is not None else None
            max_lateness = int(payload.get("max_lateness_ms", 60_000))
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": f"invalid sample payload: {exc}"}

        try:
            result = self._pipeline.ingest_batch(
                batch_key=batch_key,
                samples=samples,
                watermark_ms=watermark_ms,
                expected_rule_version=expected_int,
                max_lateness_ms=max_lateness,
            )
        except VersionConflictError as exc:
            return HTTPStatus.CONFLICT, {
                "error": "version_conflict",
                "expected_rule_version": exc.expected_version,
                "active_rule_version": exc.active_version,
                "detail": str(exc),
            }
        return HTTPStatus.OK, result.to_dict()

    def _handle_post_rollback(self, body: bytes) -> tuple[int, dict[str, Any]]:
        payload, err = self._parse_json_body(body)
        if err or payload is None:
            return HTTPStatus.BAD_REQUEST, {"error": err}

        if "register_rule" in payload and isinstance(payload["register_rule"], dict):
            rr = payload["register_rule"]
            try:
                rule = DairyRuleVersion(
                    rule_version=int(rr["rule_version"]),
                    formula_code=str(rr.get("formula_code", "WMP-26")),
                    target_moisture_pct=float(rr.get("target_moisture_pct", 3.25)),
                    enthalpy_baseline_kj=float(rr.get("enthalpy_baseline_kj", 1_000_000_520.0)),
                    moisture_scale=float(rr.get("moisture_scale", 0.5)),
                    grad_decay=float(rr.get("grad_decay", 0.92)),
                    max_grad_norm=float(rr.get("max_grad_norm", 1.5)),
                    scorch_threshold=float(rr.get("scorch_threshold", 0.55)),
                )
                registered = self._pipeline.register_rule(rule, activate=True)
                return HTTPStatus.OK, {
                    "active_rule": registered.to_dict(),
                    "action": "registered_and_activated",
                }
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": f"invalid rule definition: {exc}"}

        if "target_rule_version" not in payload:
            return HTTPStatus.BAD_REQUEST, {
                "error": "target_rule_version or register_rule is required"
            }
        try:
            target_ver = int(payload["target_rule_version"])
            res = self._pipeline.rollback_to_version(target_ver)
            return HTTPStatus.OK, res
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc)}
        except (TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}


def create_http_server(
    host: str,
    port: int,
    pipeline: SprayMilkPipeline,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given SprayMilkPipeline."""
    router = SprayApiRouter(pipeline)

    class SprayHttpHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, payload = router.dispatch("GET", self.path)
            self._send_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = router.dispatch("POST", self.path, body)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), SprayHttpHandler)
