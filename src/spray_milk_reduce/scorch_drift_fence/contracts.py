"""Contracts for scorched-powder drift detection and ring quarantine fencing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ScorchRiskScore:
    """Overflow-safe normalized scorch risk score for a single tower ring."""

    ring_zone: str
    raw_logit: float
    normalized_weight: float
    speck_mean: float
    moisture_var: float
    quarantined: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "ring_zone": self.ring_zone,
            "raw_logit": round(self.raw_logit, 8),
            "normalized_weight": round(self.normalized_weight, 12),
            "speck_mean": round(self.speck_mean, 8),
            "moisture_var": round(self.moisture_var, 10),
            "quarantined": self.quarantined,
        }


@dataclass(frozen=True, slots=True)
class RingQuarantineAction:
    """Quarantine directive emitted for an outlier ring zone."""

    ring_zone: str
    rule_version: int
    reason: str
    normalized_weight: float
    weight_dampening: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ring_zone": self.ring_zone,
            "rule_version": self.rule_version,
            "reason": self.reason,
            "normalized_weight": round(self.normalized_weight, 12),
            "weight_dampening": self.weight_dampening,
        }


@dataclass(frozen=True, slots=True)
class DriftFenceReport:
    """Drift fence evaluation report across all tower rings."""

    rule_version: int
    scorch_threshold: float
    ring_scores: dict[str, ScorchRiskScore]
    quarantined_actions: tuple[RingQuarantineAction, ...]
    weight_sum: float
    max_raw_logit: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "scorch_threshold": self.scorch_threshold,
            "weight_sum": round(self.weight_sum, 12),
            "max_raw_logit": round(self.max_raw_logit, 8),
            "quarantined_rings": [a.ring_zone for a in self.quarantined_actions],
            "actions": [a.to_dict() for a in self.quarantined_actions],
            "ring_scores": {k: v.to_dict() for k, v in self.ring_scores.items()},
        }
