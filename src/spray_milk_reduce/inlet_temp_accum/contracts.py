"""Contracts for inlet/exhaust temperature gradient micro-batch accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class InletGradStep:
    """Single finalized gradient update step for the three tower rings."""

    step_index: int
    rule_version: int
    micro_batches_merged: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    ring_gradients: dict[str, float]
    ring_temp_offsets_c: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "rule_version": self.rule_version,
            "micro_batches_merged": self.micro_batches_merged,
            "effective_lr": round(self.effective_lr, 10),
            "raw_grad_norm": round(self.raw_grad_norm, 10),
            "clipped_grad_norm": round(self.clipped_grad_norm, 10),
            "was_clipped": self.was_clipped,
            "ring_gradients": {k: round(v, 10) for k, v in self.ring_gradients.items()},
            "ring_temp_offsets_c": {
                k: round(v, 10) for k, v in self.ring_temp_offsets_c.items()
            },
        }


@dataclass(frozen=True, slots=True)
class TempControlState:
    """Current temperature control accumulator state bound to a rule version."""

    rule_version: int
    step_count: int
    pending_micro_batches: int
    version_isolation_resets: int
    ring_temp_offsets_c: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "step_count": self.step_count,
            "pending_micro_batches": self.pending_micro_batches,
            "version_isolation_resets": self.version_isolation_resets,
            "ring_temp_offsets_c": {
                k: round(v, 10) for k, v in self.ring_temp_offsets_c.items()
            },
        }


@dataclass(frozen=True, slots=True)
class GradAccumReport:
    """Summary emitted after applying or buffering a micro-batch."""

    rule_version: int
    flushed: bool
    isolated_stale_buffer: bool
    last_step: InletGradStep | None
    state: TempControlState
