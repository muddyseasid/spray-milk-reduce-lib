"""Verify phase-2 streaming state stays bounded while per-batch peak stays O(N)."""

from __future__ import annotations

import sys
import tracemalloc

sys.path.insert(0, "/workspace/src")

from spray_milk_reduce.atomizer_run_feed.service import generate_synthetic_spray_samples
from spray_milk_reduce.mixed_dynamic_packing import PackingPolicy
from spray_milk_reduce.pipeline import SprayMilkPipeline

BASE = 1_735_000_000_000


def measure_streaming_state(run_count: int, per_run: int):
    policy = PackingPolicy(expected_nozzle_count=4, watermark_age_ms=10**9)
    pipe = SprayMilkPipeline(":memory:", packing_policy=policy)
    # warm up so steady-state allocations settle
    samples = generate_synthetic_spray_samples(
        count=per_run, base_ts_ms=BASE, include_masked=False, seed=1
    )
    wm = BASE + per_run * 120 + 500
    tracemalloc.start()
    tracemalloc.reset_peak()
    for r in range(run_count):
        ts = BASE + r * 1_000_000
        chunk = generate_synthetic_spray_samples(
            count=per_run, base_ts_ms=ts, include_masked=False, seed=100 + r
        )
        wm_r = ts + per_run * 120 + 500
        pipe.ingest_packing_sub_batch(f"run-{r}", f"b-{r}", chunk, wm_r)
    _, peak = tracemalloc.get_traced_memory()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    audit = pipe.store.list_packing_runs(limit=10_000)
    buffered = pipe.store.count_packing_buffers()
    pipe.close()
    return current, peak, len(audit), buffered


if __name__ == "__main__":
    for run_count in (20, 80, 320):
        current, peak, audit, buffered = measure_streaming_state(run_count, 48)
        print(
            f"runs={run_count:4d} closed={audit:4d} buffered={buffered:2d} "
            f"current_kb={current / 1024:9.2f} peak_kb={peak / 1024:9.2f}"
        )
