"""Five-way parity verification, fault replay, and O(N) memory benchmark service."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from spray_milk_reduce.atomizer_run_feed.contracts import (
    VALID_RING_ZONES,
    FeedWindowPolicy,
    SpraySample,
)
from spray_milk_reduce.atomizer_run_feed.service import (
    AtomizerFeedService,
    generate_synthetic_spray_samples,
)
from spray_milk_reduce.dairy_snap_wal.contracts import (
    DairyRuleVersion,
    VersionConflictError,
)
from spray_milk_reduce.dairy_snap_wal.service import DairySnapWalStore
from spray_milk_reduce.inlet_temp_accum.service import InletTempAccumService
from spray_milk_reduce.powder_humid_norm.service import PowderHumidNormService
from spray_milk_reduce.scorch_drift_fence.service import ScorchDriftFenceService
from spray_milk_reduce.tower_ring_reduce.contracts import TowerReductionOutput
from spray_milk_reduce.tower_ring_reduce.service import TowerRingReduceService

from .contracts import BenchMetrics, FaultReplayResult, FiveWayParityResult


def _max_output_delta(ref: TowerReductionOutput, other: TowerReductionOutput) -> float:
    max_delta = 0.0
    for zone in VALID_RING_ZONES:
        a = ref.ring_summaries[zone]
        b = other.ring_summaries[zone]
        if a.count != b.count:
            return float("inf")
        diffs = (
            abs(a.moisture_mean - b.moisture_mean),
            abs(a.moisture_var - b.moisture_var),
            abs(a.norm_moisture_mean - b.norm_moisture_mean),
            abs(a.norm_moisture_var - b.norm_moisture_var),
            abs(a.enthalpy_mean - b.enthalpy_mean),
            abs(a.exhaust_delta_mean - b.exhaust_delta_mean),
            abs(a.speck_mean - b.speck_mean),
        )
        local_max = max(diffs)
        if local_max > max_delta:
            max_delta = local_max
    return max_delta


class SprayOrderBenchService:
    """Executes 5-way order/partition parity, fault replay, and O(N) benchmarks."""

    def __init__(self, parity_tolerance: float = 1e-12) -> None:
        self._tol = parity_tolerance
        self._feed = AtomizerFeedService()
        self._norm = PowderHumidNormService()

    def verify_five_way_parity(
        self,
        samples: Sequence[SpraySample],
        rule: DairyRuleVersion,
        watermark_ms: int,
        micro_batch_size: int = 3,
        seed: int = 9911,
    ) -> FiveWayParityResult:
        """Compare full, single, micro-batch, shuffled, and multi-shard reductions."""
        policy = FeedWindowPolicy(watermark_ms=watermark_ms, max_lateness_ms=10_000_000)
        reducer = TowerRingReduceService(rule_version=rule.rule_version)

        # 1. Full batch reference
        full_filtered = self._feed.filter_and_order("full", samples, policy)
        full_norm = self._norm.normalize_batch("full", full_filtered.valid_samples, rule)
        ref_out = reducer.reduce_batch(full_norm.samples, rule)

        # 2. Single-record streaming mode
        single_reducer = TowerRingReduceService(rule_version=rule.rule_version)
        for idx, sample in enumerate(samples):
            sf = self._feed.filter_and_order(f"s-{idx}", (sample,), policy)
            if not sf.valid_samples:
                continue
            sn = self._norm.normalize_batch(f"s-{idx}", sf.valid_samples, rule)
            single_reducer.apply_streaming_shard(f"s-{idx}", sn.samples, rule)
        single_out = single_reducer.current_output()

        # 3. Micro-batch mode
        micro_outputs: list[TowerReductionOutput] = []
        step = max(1, micro_batch_size)
        for start in range(0, len(samples), step):
            chunk = samples[start : start + step]
            mf = self._feed.filter_and_order(f"m-{start}", chunk, policy)
            mn = self._norm.normalize_batch(f"m-{start}", mf.valid_samples, rule)
            micro_outputs.append(reducer.reduce_batch(mn.samples, rule))
        micro_out = reducer.merge_outputs(micro_outputs, rule)

        # 4. Shuffled order mode
        shuffled_list = list(samples)
        random.Random(seed).shuffle(shuffled_list)
        sh_filtered = self._feed.filter_and_order("shuf", shuffled_list, policy)
        sh_norm = self._norm.normalize_batch("shuf", sh_filtered.valid_samples, rule)
        shuf_out = reducer.reduce_batch(sh_norm.samples, rule)

        # 5. Multi-shard partition mode (ring + nozzle parity)
        shards: dict[tuple[str, int], list[SpraySample]] = {}
        for sample in samples:
            shard_key = (sample.ring_zone, hash(sample.nozzle_id) & 1)
            shards.setdefault(shard_key, []).append(sample)
        shard_outputs: list[TowerReductionOutput] = []
        for idx, shard_items in enumerate(shards.values()):
            pf = self._feed.filter_and_order(f"p-{idx}", shard_items, policy)
            pn = self._norm.normalize_batch(f"p-{idx}", pf.valid_samples, rule)
            shard_outputs.append(reducer.reduce_batch(pn.samples, rule))
        shard_out = reducer.merge_outputs(shard_outputs, rule)

        # Mask zero-contribution check
        padded_samples = list(samples) + [
            SpraySample("PAD-EXTRA-1", "NZ-01", "upper", watermark_ms - 10, 888.0, 1e9 + 7777.0, 190.0, 500.0, is_padding=True),
            SpraySample("CIP-EXTRA-2", "NZ-02", "lower", watermark_ms - 20, 75.0, 1e9 + 111.0, 50.0, 0.0, cip_wash_active=True),
        ]
        pad_filtered = self._feed.filter_and_order("pad", padded_samples, policy)
        pad_norm = self._norm.normalize_batch("pad", pad_filtered.valid_samples, rule)
        pad_out = reducer.reduce_batch(pad_norm.samples, rule)

        mode_deltas = {
            "single_record": _max_output_delta(ref_out, single_out),
            "micro_batch": _max_output_delta(ref_out, micro_out),
            "shuffled": _max_output_delta(ref_out, shuf_out),
            "multi_shard": _max_output_delta(ref_out, shard_out),
        }
        mask_delta = _max_output_delta(ref_out, pad_out)
        max_delta = max(max(mode_deltas.values()), mask_delta)
        return FiveWayParityResult(
            passed=max_delta <= self._tol, rule_version=rule.rule_version,
            valid_sample_count=ref_out.total_valid_count, tolerance=self._tol,
            max_abs_delta=max_delta, mask_invariance_delta=mask_delta,
            mode_deltas=mode_deltas,
        )

    def run_throughput_memory_bench(
        self, items: int = 400, batches: int = 4
    ) -> BenchMetrics:
        """Benchmark streaming throughput, P95 latency, and tracemalloc O(N) memory."""
        item_count = max(12, items)
        batch_count = max(1, batches)
        per_batch = max(3, item_count // batch_count)
        rule = DairyRuleVersion(rule_version=1)
        reducer = TowerRingReduceService(rule_version=1, max_history_entries=16)
        grad = InletTempAccumService(rule_version=1)
        fence = ScorchDriftFenceService()
        latencies_ms: list[float] = []
        processed = 0

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t_start = time.perf_counter()

        for b_idx in range(batch_count):
            base_ts = 1_735_000_000_000 + b_idx * 20_000
            raw = generate_synthetic_spray_samples(
                count=per_batch,
                base_ts_ms=base_ts,
                include_masked=False,
                seed=9911 + b_idx,
            )
            policy = FeedWindowPolicy(watermark_ms=base_ts + per_batch * 120 + 1000)
            b_t0 = time.perf_counter()
            filtered = self._feed.filter_and_order(f"bench-{b_idx}", raw, policy)
            normed = self._norm.normalize_batch(f"bench-{b_idx}", filtered.valid_samples, rule)
            reduced = reducer.apply_streaming_shard(f"bench-{b_idx}", normed.samples, rule)
            grad.apply_full_step(reduced, rule)
            fence.evaluate_reduction(reduced, rule)
            latencies_ms.append((time.perf_counter() - b_t0) * 1000.0)
            processed += len(normed.samples)

        total_elapsed_ms = max(1e-6, (time.perf_counter() - t_start) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, int(math.ceil(0.95 * len(latencies_ms))) - 1)
        p95_ms = latencies_ms[max(0, p95_idx)]
        throughput = processed / (total_elapsed_ms / 1000.0)
        bytes_per_sample = peak_bytes / max(1, processed)
        return BenchMetrics(
            total_items=processed,
            batches=batch_count,
            elapsed_ms=total_elapsed_ms,
            throughput_samples_per_sec=throughput,
            p95_batch_latency_ms=p95_ms,
            peak_memory_kb=peak_bytes / 1024.0,
            bytes_per_sample=bytes_per_sample,
            linear_memory_ok=bytes_per_sample < 16_384.0,
        )

    def run_fault_replay(self, items: int = 48) -> FaultReplayResult:
        """Replay 5-way parity, version conflict, idempotent replay, and retraction."""
        base_ts = 1_735_000_000_000
        samples = generate_synthetic_spray_samples(
            count=max(18, items), base_ts_ms=base_ts, include_masked=True, seed=9911
        )
        watermark = base_ts + max(18, items) * 120 + 500
        rule_v1 = DairyRuleVersion(rule_version=1)
        parity = self.verify_five_way_parity(samples, rule_v1, watermark_ms=watermark)

        # SQLite WAL conflict + idempotency + gradient version isolation replay
        store = DairySnapWalStore(":memory:")
        try:
            grad = InletTempAccumService(rule_version=1)
            policy = FeedWindowPolicy(watermark_ms=watermark)
            filtered = self._feed.filter_and_order("fault-a", samples[:24], policy)
            norm_a = self._norm.normalize_batch("fault-a", filtered.valid_samples, rule_v1)
            reducer = TowerRingReduceService(rule_version=1)
            out_a = reducer.apply_streaming_shard("fault-a", norm_a.samples, rule_v1)

            c1 = store.commit_ring_batch(
                "fault-a", 1, out_a.total_valid_count, watermark, out_a.to_summary_dict()
            )
            c1_dup = store.commit_ring_batch(
                "fault-a", 1, out_a.total_valid_count, watermark, out_a.to_summary_dict()
            )
            idempotent_ok = (not c1.idempotent_replay) and c1_dup.idempotent_replay

            # Buffer partial gradient under v1, then switch to v2
            grad.accumulate_micro_batch(out_a, rule_v1)
            rule_v2 = DairyRuleVersion(
                rule_version=2, formula_code="SMP-26", target_moisture_pct=3.10, grad_decay=0.88
            )
            store.register_rule_version(rule_v2, activate=True)

            conflict_caught = False
            try:
                store.commit_ring_batch(
                    "fault-stale", 1, out_a.total_valid_count, watermark, out_a.to_summary_dict()
                )
            except VersionConflictError:
                conflict_caught = True

            isolated = grad.isolate_for_rule_switch(rule_v2)
            grad_isolated_ok = isolated and grad.get_state().pending_micro_batches == 0

            # Late shard retraction precision check
            filtered_b = self._feed.filter_and_order("fault-b", samples[24:], policy)
            norm_b = self._norm.normalize_batch("fault-b", filtered_b.valid_samples, rule_v1)
            reducer.apply_streaming_shard("fault-b", norm_b.samples, rule_v1)
            retract_res = reducer.retract_shard("fault-b", norm_b.samples, rule_v1)
            retract_delta = _max_output_delta(out_a, retract_res.updated_output)
        finally:
            store.close()

        # Extreme scorch logit stability check
        fence = ScorchDriftFenceService()
        w_hi = fence.compute_stable_weights({"upper": 1000.0, "middle": 999.0, "lower": -1000.0})
        w_lo = fence.compute_stable_weights({"upper": -999.0, "middle": -1000.0, "lower": -2999.0})
        extreme_ok = (
            all(math.isfinite(v) for v in w_hi.values())
            and abs(sum(w_hi.values()) - 1.0) < 1e-12
            and abs(w_hi["upper"] - w_lo["upper"]) < 1e-12
        )

        passed = (
            parity.passed
            and conflict_caught
            and idempotent_ok
            and grad_isolated_ok
            and retract_delta <= self._tol
            and extreme_ok
        )
        return FaultReplayResult(
            passed=passed,
            five_way_parity=parity,
            version_conflict_caught=conflict_caught,
            idempotent_replay_verified=idempotent_ok,
            grad_version_isolated=grad_isolated_ok,
            late_retraction_max_delta=retract_delta,
            extreme_scorch_weights_finite=extreme_ok,
        )
