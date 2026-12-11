"""Inlet/exhaust temperature gradient micro-batch accumulation & version isolation."""

from __future__ import annotations

import math

from spray_milk_reduce.dairy_snap_wal.contracts import DairyRuleVersion
from spray_milk_reduce.tower_ring_reduce.contracts import TowerReductionOutput

from .contracts import GradAccumReport, InletGradStep, TempControlState

_RINGS: tuple[str, ...] = ("upper", "middle", "lower")
_EXHAUST_COUPLING: float = 0.35


def _two_sum_acc(total: float, comp: float, val: float) -> tuple[float, float]:
    s = total + val
    if abs(total) >= abs(val):
        comp += (total - s) + val
    else:
        comp += (val - s) + total
    return s, comp


class InletTempAccumService:
    """Accumulates ring moisture-temperature gradients with L2 clipping & decay."""

    def __init__(
        self,
        rule_version: int = 1,
        base_lr: float = 0.4,
        exhaust_coupling: float = _EXHAUST_COUPLING,
    ) -> None:
        if base_lr <= 0.0:
            raise ValueError("base_lr must be positive")
        self._rule_version = rule_version
        self._base_lr = base_lr
        self._exhaust_coupling = exhaust_coupling
        self._step_count = 0
        self._version_resets = 0
        self._ring_offsets: dict[str, float] = {z: 0.0 for z in _RINGS}
        self._pending_batches = 0
        self._acc_sum: dict[str, float] = {z: 0.0 for z in _RINGS}
        self._acc_comp: dict[str, float] = {z: 0.0 for z in _RINGS}
        self._acc_count: dict[str, int] = {z: 0 for z in _RINGS}
        self._last_step: InletGradStep | None = None

    def _clear_pending_buffers(self) -> None:
        self._pending_batches = 0
        for z in _RINGS:
            self._acc_sum[z] = 0.0
            self._acc_comp[z] = 0.0
            self._acc_count[z] = 0

    def isolate_for_rule_switch(self, new_rule: DairyRuleVersion) -> bool:
        """Discard stale un-flushed gradients and rebind to the new rule version."""
        had_stale = self._pending_batches > 0 or self._rule_version != new_rule.rule_version
        if self._rule_version != new_rule.rule_version:
            self._rule_version = new_rule.rule_version
            self._step_count = 0
            self._ring_offsets = {z: 0.0 for z in _RINGS}
            self._last_step = None
            self._version_resets += 1
        self._clear_pending_buffers()
        return had_stale

    def accumulate_micro_batch(
        self,
        reduction: TowerReductionOutput,
        rule: DairyRuleVersion,
    ) -> GradAccumReport:
        """Buffer count-weighted ring residual gradients from a micro-batch."""
        isolated = False
        if rule.rule_version != self._rule_version:
            isolated = self.isolate_for_rule_switch(rule)
        if reduction.rule_version != rule.rule_version:
            raise ValueError(
                f"Reduction rule v{reduction.rule_version} != active rule v{rule.rule_version}"
            )

        for z in _RINGS:
            summary = reduction.ring_summaries[z]
            if summary.count <= 0:
                continue
            grad_contrib = summary.count * (
                summary.norm_moisture_mean
                - self._exhaust_coupling * summary.exhaust_delta_mean
            )
            new_sum, new_comp = _two_sum_acc(
                self._acc_sum[z], self._acc_comp[z], grad_contrib
            )
            self._acc_sum[z] = new_sum
            self._acc_comp[z] = new_comp
            self._acc_count[z] += summary.count

        self._pending_batches += 1
        return GradAccumReport(
            rule_version=self._rule_version,
            flushed=False,
            isolated_stale_buffer=isolated,
            last_step=self._last_step,
            state=self.get_state(),
        )

    def finalize_step(self, rule: DairyRuleVersion) -> GradAccumReport:
        """Apply mean gradient, L2 norm clipping, and version-bound decay update."""
        if rule.rule_version != self._rule_version:
            isolated = self.isolate_for_rule_switch(rule)
            return GradAccumReport(
                rule_version=self._rule_version,
                flushed=False,
                isolated_stale_buffer=isolated,
                last_step=self._last_step,
                state=self.get_state(),
            )
        if self._pending_batches == 0:
            return GradAccumReport(
                rule_version=self._rule_version,
                flushed=False,
                isolated_stale_buffer=False,
                last_step=self._last_step,
                state=self.get_state(),
            )

        raw_grads: dict[str, float] = {}
        for z in _RINGS:
            cnt = self._acc_count[z]
            if cnt > 0:
                raw_grads[z] = (self._acc_sum[z] + self._acc_comp[z]) / cnt
            else:
                raw_grads[z] = 0.0

        raw_norm = math.sqrt(sum(g * g for g in raw_grads.values()))
        max_norm = max(1e-9, rule.max_grad_norm)
        was_clipped = raw_norm > max_norm
        scale = (max_norm / raw_norm) if was_clipped else 1.0
        clipped_grads = {z: raw_grads[z] * scale for z in _RINGS}
        clipped_norm = math.sqrt(sum(g * g for g in clipped_grads.values()))

        effective_lr = self._base_lr * (rule.grad_decay ** self._step_count)
        for z in _RINGS:
            self._ring_offsets[z] += effective_lr * clipped_grads[z]

        self._step_count += 1
        step = InletGradStep(
            step_index=self._step_count,
            rule_version=self._rule_version,
            micro_batches_merged=self._pending_batches,
            effective_lr=effective_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            ring_gradients=clipped_grads,
            ring_temp_offsets_c=dict(self._ring_offsets),
        )
        self._last_step = step
        self._clear_pending_buffers()
        return GradAccumReport(
            rule_version=self._rule_version,
            flushed=True,
            isolated_stale_buffer=False,
            last_step=step,
            state=self.get_state(),
        )

    def apply_full_step(
        self,
        reduction: TowerReductionOutput,
        rule: DairyRuleVersion,
    ) -> GradAccumReport:
        """Convenience helper to accumulate one reduction and immediately finalize."""
        buf_report = self.accumulate_micro_batch(reduction, rule)
        step_report = self.finalize_step(rule)
        return GradAccumReport(
            rule_version=step_report.rule_version,
            flushed=step_report.flushed,
            isolated_stale_buffer=buf_report.isolated_stale_buffer,
            last_step=step_report.last_step,
            state=step_report.state,
        )

    def get_state(self) -> TempControlState:
        """Return immutable snapshot of current control accumulator state."""
        return TempControlState(
            rule_version=self._rule_version,
            step_count=self._step_count,
            pending_micro_batches=self._pending_batches,
            version_isolation_resets=self._version_resets,
            ring_temp_offsets_c=dict(self._ring_offsets),
        )

    def snapshot(self) -> dict:
        """Serialize the full accumulator (including pending buffers) for WAL."""
        return {
            "rule_version": self._rule_version,
            "step_count": self._step_count,
            "version_resets": self._version_resets,
            "ring_offsets": dict(self._ring_offsets),
            "pending_batches": self._pending_batches,
            "acc_sum": dict(self._acc_sum),
            "acc_comp": dict(self._acc_comp),
            "acc_count": dict(self._acc_count),
        }

    def restore(self, payload: dict) -> None:
        """Rebuild accumulator state after a process restart from a WAL snapshot."""
        self._rule_version = int(payload["rule_version"])
        self._step_count = int(payload["step_count"])
        self._version_resets = int(payload.get("version_resets", 0))
        self._ring_offsets = {z: float(payload["ring_offsets"].get(z, 0.0)) for z in _RINGS}
        self._pending_batches = int(payload.get("pending_batches", 0))
        self._acc_sum = {z: float(payload.get("acc_sum", {}).get(z, 0.0)) for z in _RINGS}
        self._acc_comp = {z: float(payload.get("acc_comp", {}).get(z, 0.0)) for z in _RINGS}
        self._acc_count = {z: int(payload.get("acc_count", {}).get(z, 0)) for z in _RINGS}
        self._last_step = None
