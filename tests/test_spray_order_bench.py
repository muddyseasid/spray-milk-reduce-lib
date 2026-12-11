"""Dedicated unit tests for spray_order_bench."""

from __future__ import annotations

import unittest

from spray_milk_reduce.atomizer_run_feed import generate_synthetic_spray_samples
from spray_milk_reduce.dairy_snap_wal import DairyRuleVersion
from spray_milk_reduce.spray_order_bench import SprayOrderBenchService


class TestSprayOrderBench(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SprayOrderBenchService(parity_tolerance=1e-12)
        self.rule = DairyRuleVersion(rule_version=1)

    def test_five_way_parity_passes_under_tolerance(self) -> None:
        base_ts = 1_735_000_000_000
        samples = generate_synthetic_spray_samples(
            count=36, base_ts_ms=base_ts, include_masked=True, seed=9911
        )
        res = self.svc.verify_five_way_parity(
            samples, self.rule, watermark_ms=base_ts + 36 * 120 + 500, micro_batch_size=4
        )
        self.assertTrue(res.passed)
        self.assertLessEqual(res.max_abs_delta, 1e-12)
        self.assertLessEqual(res.mask_invariance_delta, 1e-12)
        self.assertEqual(res.valid_sample_count, 36)

    def test_five_way_parity_holds_for_high_enthalpy_offset(self) -> None:
        base_ts = 1_735_000_000_000
        samples = generate_synthetic_spray_samples(
            count=27,
            base_ts_ms=base_ts,
            enthalpy_offset=2_000_000_000.0,
            include_masked=False,
            seed=1234,
        )
        res = self.svc.verify_five_way_parity(
            samples, self.rule, watermark_ms=base_ts + 27 * 120 + 100
        )
        self.assertTrue(res.passed)
        for delta in res.mode_deltas.values():
            self.assertLessEqual(delta, 1e-12)

    def test_fault_replay_verifies_all_safety_invariants(self) -> None:
        report = self.svc.run_fault_replay(items=36)
        self.assertTrue(report.passed)
        self.assertTrue(report.five_way_parity.passed)
        self.assertTrue(report.version_conflict_caught)
        self.assertTrue(report.idempotent_replay_verified)
        self.assertTrue(report.grad_version_isolated)
        self.assertLessEqual(report.late_retraction_max_delta, 1e-12)
        self.assertTrue(report.extreme_scorch_weights_finite)

    def test_throughput_memory_bench_reports_linear_memory(self) -> None:
        m = self.svc.run_throughput_memory_bench(items=90, batches=3)
        self.assertEqual(m.total_items, 90)
        self.assertGreater(m.throughput_samples_per_sec, 0.0)
        self.assertGreaterEqual(m.p95_batch_latency_ms, 0.0)
        self.assertTrue(m.linear_memory_ok)

    def test_memory_scales_linearly_across_batch_sizes(self) -> None:
        small = self.svc.run_throughput_memory_bench(items=60, batches=3)
        large = self.svc.run_throughput_memory_bench(items=180, batches=6)
        self.assertTrue(small.linear_memory_ok)
        self.assertTrue(large.linear_memory_ok)
        self.assertLess(large.peak_memory_kb, max(small.peak_memory_kb * 8.0, 2048.0))

    def test_bench_result_serialization_keys(self) -> None:
        report = self.svc.run_fault_replay(items=24).to_dict()
        self.assertIn("five_way_parity", report)
        self.assertIn("late_retraction_max_delta", report)
        self.assertTrue(report["passed"])


if __name__ == "__main__":
    unittest.main()
