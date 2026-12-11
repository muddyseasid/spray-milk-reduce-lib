"""Contracts for canonical binary-tree tower ring reduction and retraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DoubleDouble = tuple[float, float]


@dataclass(frozen=True, slots=True)
class RingAccumulatorState:
    """Constant-size double-double sufficient statistics for one tower ring."""

    ring_zone: str
    rule_version: int
    count: int
    moisture_mean_dd: DoubleDouble
    moisture_ssq_dd: DoubleDouble
    norm_moisture_mean_dd: DoubleDouble
    norm_moisture_ssq_dd: DoubleDouble
    enthalpy_mean_dd: DoubleDouble
    exhaust_delta_sum_dd: DoubleDouble
    speck_sum_dd: DoubleDouble

    def to_summary(self) -> RingReductionSummary:
        """Project exact double-double state to rounded float summary."""
        if self.count <= 0:
            return RingReductionSummary(
                ring_zone=self.ring_zone,
                rule_version=self.rule_version,
                count=0,
                moisture_mean=0.0,
                moisture_var=0.0,
                norm_moisture_mean=0.0,
                norm_moisture_var=0.0,
                enthalpy_mean=0.0,
                exhaust_delta_mean=0.0,
                speck_mean=0.0,
            )
        m_mean = self.moisture_mean_dd[0] + self.moisture_mean_dd[1]
        m_var = max(0.0, (self.moisture_ssq_dd[0] + self.moisture_ssq_dd[1]) / self.count)
        nm_mean = self.norm_moisture_mean_dd[0] + self.norm_moisture_mean_dd[1]
        nm_var = max(
            0.0,
            (self.norm_moisture_ssq_dd[0] + self.norm_moisture_ssq_dd[1]) / self.count,
        )
        e_mean = self.enthalpy_mean_dd[0] + self.enthalpy_mean_dd[1]
        ex_mean = (self.exhaust_delta_sum_dd[0] + self.exhaust_delta_sum_dd[1]) / self.count
        sp_mean = (self.speck_sum_dd[0] + self.speck_sum_dd[1]) / self.count
        return RingReductionSummary(
            ring_zone=self.ring_zone,
            rule_version=self.rule_version,
            count=self.count,
            moisture_mean=m_mean,
            moisture_var=m_var,
            norm_moisture_mean=nm_mean,
            norm_moisture_var=nm_var,
            enthalpy_mean=e_mean,
            exhaust_delta_mean=ex_mean,
            speck_mean=sp_mean,
        )


@dataclass(frozen=True, slots=True)
class RingReductionSummary:
    """Float-projected reduction statistics for one tower ring."""

    ring_zone: str
    rule_version: int
    count: int
    moisture_mean: float
    moisture_var: float
    norm_moisture_mean: float
    norm_moisture_var: float
    enthalpy_mean: float
    exhaust_delta_mean: float
    speck_mean: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "ring_zone": self.ring_zone,
            "rule_version": self.rule_version,
            "count": self.count,
            "moisture_mean": round(self.moisture_mean, 12),
            "moisture_var": round(self.moisture_var, 12),
            "norm_moisture_mean": round(self.norm_moisture_mean, 12),
            "norm_moisture_var": round(self.norm_moisture_var, 12),
            "enthalpy_mean": round(self.enthalpy_mean, 6),
            "exhaust_delta_mean": round(self.exhaust_delta_mean, 12),
            "speck_mean": round(self.speck_mean, 12),
        }


@dataclass(frozen=True, slots=True)
class TowerReductionOutput:
    """Complete reduction snapshot across upper, middle, and lower rings."""

    rule_version: int
    total_valid_count: int
    ring_states: dict[str, RingAccumulatorState]
    ring_summaries: dict[str, RingReductionSummary]
    pack_strategy: str = "canonical_ring"
    nozzle_summaries: tuple[NozzleMoistureSummary, ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "total_valid_count": self.total_valid_count,
            "rings": {z: s.to_dict() for z, s in self.ring_summaries.items()},
        }

    def to_nozzle_dict(self) -> dict[str, dict[str, dict[str, Any]]]:
        """Project nozzle summaries as ``{nozzle_id: {ring_zone: summary}}``."""
        grouped: dict[str, dict[str, dict[str, Any]]] = {}
        for summary in self.nozzle_summaries:
            grouped.setdefault(summary.nozzle_id, {})[summary.ring_zone] = summary.to_dict()
        return grouped


@dataclass(frozen=True, slots=True)
class NozzleMoistureSummary:
    """Per-nozzle, per-ring moisture sufficient-statistics projection (phase 2).

    The nozzle accumulator uses the identical double-double merge kernel as the
    ring accumulator, so mixed-report and single-report feeds produce bit-stable
    results and rolling the nozzle summaries back up by ring reproduces the
    ring-level summary exactly.
    """

    nozzle_id: str
    ring_zone: str
    rule_version: int
    count: int
    moisture_mean: float
    moisture_var: float
    norm_moisture_mean: float
    norm_moisture_mean_var: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "nozzle_id": self.nozzle_id,
            "ring_zone": self.ring_zone,
            "rule_version": self.rule_version,
            "count": self.count,
            "moisture_mean": round(self.moisture_mean, 12),
            "moisture_var": round(self.moisture_var, 12),
            "norm_moisture_mean": round(self.norm_moisture_mean, 12),
            "norm_moisture_mean_var": round(self.norm_moisture_mean_var, 12),
        }


@dataclass(frozen=True, slots=True)
class RetractionResult:
    """Outcome of subtracting a retracted late shard from tower ring state."""

    retracted_batch_key: str
    rule_version: int
    retracted_count: int
    updated_output: TowerReductionOutput
