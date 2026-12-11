"""Command-line entrypoint for demo, bench, fault-replay, and serve."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from spray_milk_reduce.atomizer_run_feed.service import (
    generate_synthetic_spray_samples,
)
from spray_milk_reduce.http_api import create_http_server
from spray_milk_reduce.pipeline import SprayMilkPipeline
from spray_milk_reduce.spray_order_bench.service import SprayOrderBenchService


def run_demo(count: int = 36, db_path: str = ":memory:") -> dict:
    """Run full synthetic dairy spray-dryer batch pipeline and return diagnostics."""
    base_ts = 1_735_000_000_000
    samples = generate_synthetic_spray_samples(
        count=count,
        base_ts_ms=base_ts,
        enthalpy_offset=1_000_000_000.0,
        include_masked=True,
        seed=9911,
    )
    watermark_ms = base_ts + count * 120 + 500
    pipeline = SprayMilkPipeline(db_path=db_path)
    try:
        run_res = pipeline.ingest_batch(
            batch_key="demo-tower-run-001",
            samples=samples,
            watermark_ms=watermark_ms,
        )
        parity = pipeline.run_parity_check(samples, watermark_ms=watermark_ms)
        return {
            "command": "demo",
            "active_rule_version": run_res.rule_version,
            "checkpoint_digest": run_res.checkpoint_digest,
            "watermark_ms": run_res.watermark_ms,
            "received_count": run_res.received_count,
            "valid_count": run_res.valid_count,
            "isolated_count": run_res.isolated_count,
            "five_way_parity_passed": parity["passed"],
            "batch_parity_max_delta": parity["max_abs_delta"],
            "ring_summaries": run_res.ring_summaries,
            "drift_report": run_res.drift_report,
        }
    finally:
        pipeline.close()


def run_bench(items: int = 400, batches: int = 4) -> dict:
    """Run throughput, P95 latency, and tracemalloc O(N) benchmark."""
    bench = SprayOrderBenchService()
    metrics = bench.run_throughput_memory_bench(items=items, batches=batches)
    return {
        "command": "bench",
        **metrics.to_dict(),
    }


def run_fault_replay(items: int = 48) -> dict:
    """Run 5-way parity, version conflict, idempotent replay, and retraction suite."""
    bench = SprayOrderBenchService()
    report = bench.run_fault_replay(items=items)
    return {
        "command": "fault-replay",
        **report.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spray_milk_reduce",
        description="Dairy spray-dryer milk powder moisture micro-batch alignment CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end synthetic spray-dryer pipeline")
    demo_p.add_argument("--items", type=int, default=36, help="Synthetic sample count")
    demo_p.add_argument("--db", type=str, default=":memory:", help="SQLite database path")

    bench_p = sub.add_parser("bench", help="Run throughput, P95 latency, and memory bench")
    bench_p.add_argument("--items", type=int, default=400, help="Total sample count")
    bench_p.add_argument("--batches", type=int, default=4, help="Number of micro-batches")

    fault_p = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify 5-way parity, concurrent rule switch, and late retraction",
    )
    fault_p.add_argument("--items", type=int, default=48, help="Sample count for replay")

    serve_p = sub.add_parser("serve", help="Start pure-stdlib HTTP API server")
    serve_p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument("--db", type=str, default=":memory:", help="SQLite database path")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        output = run_demo(count=args.items, db_path=args.db)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if output["five_way_parity_passed"] else 1

    if args.subcommand == "bench":
        output = run_bench(items=args.items, batches=args.batches)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if output["linear_memory_ok"] else 1

    if args.subcommand in ("fault-replay", "fuzz"):
        output = run_fault_replay(items=args.items)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if output["passed"] else 1

    if args.subcommand == "serve":
        pipeline = SprayMilkPipeline(db_path=args.db)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            print(
                json.dumps(
                    {
                        "event": "server_started",
                        "host": args.host,
                        "port": args.port,
                        "active_rule_version": pipeline.active_rule().rule_version,
                    }
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
