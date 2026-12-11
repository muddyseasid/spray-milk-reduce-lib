"""Phase-2 vs v1 throughput / peak-memory comparison (not part of the shipped package)."""

from __future__ import annotations

import sys
import time
import tracemalloc

sys.path.insert(0, "/workspace/src")

from spray_milk_reduce.atomizer_run_feed.service import (
    generate_synthetic_spray_samples,
)
from spray_milk_reduce.atomizer_run_feed.contracts import FeedWindowPolicy
from spray_milk_reduce.dairy_snap_wal.contracts import DairyRuleVersion
from spray_milk_reduce.inlet_temp_accum.service import InletTempAccumService
from spray_milk_reduce.mixed_dynamic_packing import PackingPolicy
from spray_milk_reduce.pipeline import SprayMilkPipeline
from spray_milk_reduce.powder_humid_norm.service import PowderHumidNormService
from spray_milk_reduce.scorch_drift_fence.service import ScorchDriftFenceService
from spray_milk_reduce.atomizer_run_feed.service import AtomizerFeedService
from spray_milk_reduce.tower_ring_reduce.service import TowerRingReduceService

BASE_TS = 1_735_000_000_000
ITEMS = 600
BATCHES = 6


def _dataset():
    per_batch = ITEMS // BATCHES
    chunks = []
    for b in range(BATCHES):
        raw = generate_synthetic_spray_samples(
            count=per_batch,
            base_ts_ms=BASE_TS + b * 20_000,
            include_masked=False,
            seed=9911 + b,
        )
        wm = BASE_TS + b * 20_000 + per_batch * 120 + 1000
        chunks.append((raw, wm))
    return chunks


def bench_v1(chunks):
    rule = DairyRuleVersion(rule_version=1)
    feed = AtomizerFeedService()
    norm = PowderHumidNormService()
    reducer = TowerRingReduceService(rule_version=1, max_history_entries=16)
    grad = InletTempAccumService(rule_version=1)
    fence = ScorchDriftFenceService()
    tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    processed = 0
    for b, (raw, wm) in enumerate(chunks):
        policy = FeedWindowPolicy(watermark_ms=wm)
        filtered = feed.filter_and_order(f"v1-{b}", raw, policy)
        normed = norm.normalize_batch(f"v1-{b}", filtered.valid_samples, rule)
        reduced = reducer.apply_streaming_shard(f"v1-{b}", normed.samples, rule)
        grad.apply_full_step(reduced, rule)
        fence.evaluate_reduction(reduced, rule)
        processed += len(normed.samples)
    elapsed = (time.perf_counter() - t0) * 1000.0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return elapsed, peak / 1024.0, processed


def bench_v2_packing(chunks):
    policy = PackingPolicy(
        expected_nozzle_count=4,
        max_buffered_samples=4096,
        watermark_age_ms=10**9,
    )
    pipe = SprayMilkPipeline(":memory:", packing_policy=policy)
    tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    processed = 0
    # feed each chunk as a distinct sub-batch inside one long-lived logical run
    for b, (raw, wm) in enumerate(chunks):
        res = pipe.ingest_packing_sub_batch("bench-run", f"pack-{b}", raw, wm)
        processed += res["valid_count"]
    pipe.flush_packing_run("bench-run")
    elapsed = (time.perf_counter() - t0) * 1000.0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    pipe.close()
    return elapsed, peak / 1024.0, processed


def bench_v2_nozzle_split(chunks):
    # Worst case for packing bookkeeping: every sub-batch is one nozzle.
    policy = PackingPolicy(
        expected_nozzle_count=4,
        max_buffered_samples=4096,
        watermark_age_ms=10**9,
    )
    pipe = SprayMilkPipeline(":memory:", packing_policy=policy)
    tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    processed = 0
    run_seq = 0
    for b, (raw, wm) in enumerate(chunks):
        by_nozzle: dict[str, list] = {}
        for s in raw:
            by_nozzle.setdefault(s.nozzle_id, []).append(s)
        for nz, group in sorted(by_nozzle.items()):
            res = pipe.ingest_packing_sub_batch(
                f"nrun-{run_seq}", f"pack-{b}-{nz}", group, wm
            )
            processed += res["valid_count"]
            if res["packing_decision"]["flushed"]:
                run_seq += 1
    for run_id in pipe.get_packing_state()["open_runs"]:
        pipe.flush_packing_run(run_id["run_id"])
    elapsed = (time.perf_counter() - t0) * 1000.0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    pipe.close()
    return elapsed, peak / 1024.0, processed


if __name__ == "__main__":
    chunks = _dataset()
    v1 = bench_v1(chunks)
    v2 = bench_v2_packing(chunks)
    v2s = bench_v2_nozzle_split(chunks)
    for name, (elapsed, peak_kb, processed) in (
        ("v1_original", v1),
        ("v2_packing", v2),
        ("v2_nozzle_split", v2s),
    ):
        print(
            f"{name:18s} processed={processed:4d} elapsed_ms={elapsed:9.3f} "
            f"peak_kb={peak_kb:9.2f} kb_per_sample={peak_kb / processed:7.3f}"
        )
    print()
    print(f"v2/v1 elapsed ratio:            {v2[0] / v1[0]:.2f}")
    print(f"v2-split/v1 elapsed ratio:      {v2s[0] / v1[0]:.2f}")
    print(f"v2/v1 peak-memory ratio:        {v2[1] / v1[1]:.2f}")
    print(f"v2-split/v1 peak-memory ratio:  {v2s[1] / v1[1]:.2f}")
