"""Overflow/underflow-safe scorch risk weighting and outlier ring quarantine."""

from __future__ import annotations

import math
from typing import Mapping

from spray_milk_reduce.dairy_snap_wal.contracts import DairyRuleVersion
from spray_milk_reduce.tower_ring_reduce.contracts import TowerReductionOutput

from .contracts import DriftFenceReport, RingQuarantineAction, ScorchRiskScore

_RINGS: tuple[str, ...] = ("upper", "middle", "lower")


def _compensated_total(values: list[float]) -> float:
    total = 0.0
    comp = 0.0
    for val in values:
        t = total + val
        if abs(total) >= abs(val):
            comp += (total - t) + val
        else:
            comp += (val - t) + total
        total = t
    return total + comp


class ScorchDriftFenceService:
    """Monitors scorched powder speck & wall-sticking drift with stable weights."""

    def __init__(
        self,
        speck_logit_gain: float = 0.85,
        variance_logit_gain: float = 1.4,
        exhaust_logit_gain: float = 0.3,
        critical_speck_limit: float = 6.5,
    ) -> None:
        self._speck_gain = speck_logit_gain
        self._var_gain = variance_logit_gain
        self._exhaust_gain = exhaust_logit_gain
        self._critical_speck_limit = critical_speck_limit
        self._last_report: DriftFenceReport | None = None

    def compute_stable_weights(self, raw_logits: Mapping[str, float]) -> dict[str, float]:
        """Compute max-shifted normalized exponential weights safe from +/-1e4 logits."""
        if not raw_logits:
            return {}
        finite_items: list[tuple[str, float]] = []
        for key, val in raw_logits.items():
            if math.isnan(val) or math.isinf(val):
                finite_items.append((key, -1e9 if val != float("inf") else 1e9))
            else:
                finite_items.append((key, float(val)))

        max_logit = max(val for _, val in finite_items)
        shifted_exps: list[tuple[str, float]] = []
        for key, val in finite_items:
            diff = val - max_logit
            # Clamp extreme negative diffs to avoid redundant subnormal underflow ops
            exp_val = 0.0 if diff < -745.0 else math.exp(diff)
            shifted_exps.append((key, exp_val))

        denom = _compensated_total([v for _, v in shifted_exps])
        if denom <= 0.0 or math.isnan(denom) or math.isinf(denom):
            uniform = 1.0 / len(finite_items)
            return {key: uniform for key, _ in finite_items}
        return {key: val / denom for key, val in shifted_exps}

    def compute_bounded_ratio(self, numerator: float, denominator: float, cap: float = 1e6) -> float:
        """Compute finite bounded ratio resistant to zero or extreme denominator."""
        if math.isnan(numerator) or math.isnan(denominator):
            return 0.0
        if abs(denominator) < 1e-12:
            if abs(numerator) < 1e-12:
                return 0.0
            return cap if numerator > 0 else -cap
        ratio = numerator / denominator
        if ratio > cap:
            return cap
        if ratio < -cap:
            return -cap
        return ratio

    def evaluate_reduction(
        self,
        reduction: TowerReductionOutput,
        rule: DairyRuleVersion,
    ) -> DriftFenceReport:
        """Evaluate ring scorch risk weights and emit quarantine actions."""
        raw_logits: dict[str, float] = {}
        active_rings: list[str] = []
        for z in _RINGS:
            summary = reduction.ring_summaries[z]
            if summary.count <= 0:
                continue
            active_rings.append(z)
            logit = (
                self._speck_gain * summary.speck_mean
                + self._var_gain * summary.moisture_var
                + self._exhaust_gain * max(0.0, summary.exhaust_delta_mean)
            )
            raw_logits[z] = logit

        weights = self.compute_stable_weights(raw_logits)
        scores: dict[str, ScorchRiskScore] = {}
        actions: list[RingQuarantineAction] = []

        for z in _RINGS:
            summary = reduction.ring_summaries[z]
            if z not in weights:
                scores[z] = ScorchRiskScore(
                    ring_zone=z,
                    raw_logit=0.0,
                    normalized_weight=0.0,
                    speck_mean=0.0,
                    moisture_var=0.0,
                    quarantined=False,
                )
                continue
            w = weights[z]
            over_weight = w >= rule.scorch_threshold and len(active_rings) > 1
            over_speck = summary.speck_mean >= self._critical_speck_limit
            quarantined = over_weight or over_speck
            if quarantined:
                reason = (
                    "critical_speck_limit"
                    if over_speck
                    else f"scorch_weight_exceeds_{rule.scorch_threshold:.2f}"
                )
                actions.append(
                    RingQuarantineAction(
                        ring_zone=z,
                        rule_version=rule.rule_version,
                        reason=reason,
                        normalized_weight=w,
                        weight_dampening=0.0,
                    )
                )
            scores[z] = ScorchRiskScore(
                ring_zone=z,
                raw_logit=raw_logits[z],
                normalized_weight=w,
                speck_mean=summary.speck_mean,
                moisture_var=summary.moisture_var,
                quarantined=quarantined,
            )

        weight_sum = _compensated_total([s.normalized_weight for s in scores.values()])
        max_raw = max(raw_logits.values()) if raw_logits else 0.0
        report = DriftFenceReport(
            rule_version=rule.rule_version,
            scorch_threshold=rule.scorch_threshold,
            ring_scores=scores,
            quarantined_actions=tuple(actions),
            weight_sum=weight_sum,
            max_raw_logit=max_raw,
        )
        self._last_report = report
        return report

    def last_report(self) -> DriftFenceReport | None:
        """Return most recent drift fence evaluation report."""
        return self._last_report
