"""Canonical-key binary-tree reduction with error-free double-double arithmetic."""

from __future__ import annotations

from collections import deque
from typing import Sequence

from spray_milk_reduce.dairy_snap_wal.contracts import DairyRuleVersion
from spray_milk_reduce.powder_humid_norm.contracts import NormalizedPowderSample

from .contracts import DoubleDouble, RetractionResult, RingAccumulatorState, TowerReductionOutput

_RING_ZONES: tuple[str, ...] = ("upper", "middle", "lower")
_SPLIT: float = 134217729.0  # 2**27 + 1 for exact Dekker product split
_ZERO_DD: DoubleDouble = (0.0, 0.0)


def _two_sum(a: float, b: float) -> DoubleDouble:
    s = a + b
    v = s - a
    return (s, (a - (s - v)) + (b - v))


def _two_prod(a: float, b: float) -> DoubleDouble:
    p = a * b
    ca = _SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    return (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)


def _dd_add(a: DoubleDouble, b: DoubleDouble) -> DoubleDouble:
    sh, sl = _two_sum(a[0], b[0])
    th, tl = _two_sum(a[1], b[1])
    sh, e1 = _two_sum(sh, sl + th)
    return _two_sum(sh, e1 + tl)


def _dd_sub(a: DoubleDouble, b: DoubleDouble) -> DoubleDouble:
    return _dd_add(a, (-b[0], -b[1]))


def _dd_mul(a: DoubleDouble, b: DoubleDouble) -> DoubleDouble:
    ph, pl = _two_prod(a[0], b[0])
    return _two_sum(ph, pl + a[0] * b[1] + a[1] * b[0])


def _dd_mul_int(a: DoubleDouble, k: int) -> DoubleDouble:
    return _dd_mul(a, (float(k), 0.0))


def _dd_div_int(a: DoubleDouble, k: int) -> DoubleDouble:
    kf = float(k)
    q1 = a[0] / kf
    rem = _dd_sub(a, _two_prod(q1, kf))
    return _two_sum(q1, (rem[0] + rem[1]) / kf)


def _empty_ring_state(ring_zone: str, rule_version: int) -> RingAccumulatorState:
    return RingAccumulatorState(
        ring_zone, rule_version, 0,
        _ZERO_DD, _ZERO_DD, _ZERO_DD, _ZERO_DD, _ZERO_DD, _ZERO_DD, _ZERO_DD,
    )


def _leaf_state(sample: NormalizedPowderSample) -> RingAccumulatorState:
    return RingAccumulatorState(
        sample.ring_zone, sample.rule_version, 1,
        (sample.moisture_pct, 0.0), _ZERO_DD,
        (sample.norm_moisture, 0.0), _ZERO_DD,
        (sample.inlet_enthalpy_kj, 0.0),
        (sample.exhaust_delta_norm, 0.0), (sample.speck_index, 0.0),
    )


def _merge_mean_ssq(
    n_a: int, mean_a: DoubleDouble, ssq_a: DoubleDouble,
    n_b: int, mean_b: DoubleDouble, ssq_b: DoubleDouble,
) -> tuple[DoubleDouble, DoubleDouble]:
    n_tot = n_a + n_b
    delta = _dd_sub(mean_b, mean_a)
    delta_per_n = _dd_div_int(delta, n_tot)
    mean_new = _dd_add(mean_a, _dd_mul_int(delta_per_n, n_b))
    cross = _dd_mul_int(_dd_mul(delta, delta_per_n), n_a * n_b)
    return mean_new, _dd_add(_dd_add(ssq_a, ssq_b), cross)


def _retract_mean_ssq(
    n_tot: int, mean_tot: DoubleDouble, ssq_tot: DoubleDouble,
    n_rem: int, mean_rem: DoubleDouble, ssq_rem: DoubleDouble,
) -> tuple[DoubleDouble, DoubleDouble]:
    n_new = n_tot - n_rem
    if n_new <= 0:
        return _ZERO_DD, _ZERO_DD
    mean_new = _dd_div_int(
        _dd_sub(_dd_mul_int(mean_tot, n_tot), _dd_mul_int(mean_rem, n_rem)), n_new
    )
    delta = _dd_sub(mean_rem, mean_new)
    cross = _dd_mul_int(_dd_mul(delta, _dd_div_int(delta, n_tot)), n_rem * n_new)
    ssq_new = _dd_sub(_dd_sub(ssq_tot, ssq_rem), cross)
    return mean_new, (_ZERO_DD if ssq_new[0] + ssq_new[1] < 0.0 else ssq_new)


class TowerRingReduceService:
    """Order- and partition-invariant canonical binary-tree reducer for tower rings."""

    def __init__(self, rule_version: int = 1, max_history_entries: int = 32) -> None:
        self._rule_version = rule_version
        self._ring_states = {z: _empty_ring_state(z, rule_version) for z in _RING_ZONES}
        self._recent_shard_states: deque[tuple[str, dict[str, RingAccumulatorState]]] = deque(
            maxlen=max(1, max_history_entries)
        )

    @property
    def rule_version(self) -> int:
        return self._rule_version

    def reset_for_rule(self, rule: DairyRuleVersion) -> None:
        """Reset streaming ring accumulators when rule version switches."""
        self._rule_version = rule.rule_version
        self._ring_states = {z: _empty_ring_state(z, rule.rule_version) for z in _RING_ZONES}
        self._recent_shard_states.clear()

    def merge_ring_states(
        self, a: RingAccumulatorState, b: RingAccumulatorState
    ) -> RingAccumulatorState:
        """Associative exact merge of two double-double ring accumulator states."""
        if a.ring_zone != b.ring_zone:
            raise ValueError(f"Cannot merge distinct rings: {a.ring_zone} vs {b.ring_zone}")
        if a.rule_version != b.rule_version:
            raise ValueError(
                f"Cannot merge mismatched rule versions: {a.rule_version} vs {b.rule_version}"
            )
        if a.count == 0:
            return b
        if b.count == 0:
            return a
        m_mean, m_ssq = _merge_mean_ssq(
            a.count, a.moisture_mean_dd, a.moisture_ssq_dd,
            b.count, b.moisture_mean_dd, b.moisture_ssq_dd,
        )
        nm_mean, nm_ssq = _merge_mean_ssq(
            a.count, a.norm_moisture_mean_dd, a.norm_moisture_ssq_dd,
            b.count, b.norm_moisture_mean_dd, b.norm_moisture_ssq_dd,
        )
        e_mean, _ = _merge_mean_ssq(
            a.count, a.enthalpy_mean_dd, _ZERO_DD, b.count, b.enthalpy_mean_dd, _ZERO_DD
        )
        return RingAccumulatorState(
            a.ring_zone, a.rule_version, a.count + b.count,
            m_mean, m_ssq, nm_mean, nm_ssq, e_mean,
            _dd_add(a.exhaust_delta_sum_dd, b.exhaust_delta_sum_dd),
            _dd_add(a.speck_sum_dd, b.speck_sum_dd),
        )

    def _binary_tree_fold(
        self, ring_zone: str, rule_version: int, samples: Sequence[NormalizedPowderSample]
    ) -> RingAccumulatorState:
        """Sort by canonical key and fold via deterministic pairwise binary tree."""
        if not samples:
            return _empty_ring_state(ring_zone, rule_version)
        level = [_leaf_state(s) for s in sorted(samples, key=lambda x: x.canonical_key())]
        while len(level) > 1:
            next_level: list[RingAccumulatorState] = []
            for idx in range(0, len(level), 2):
                if idx + 1 < len(level):
                    next_level.append(self.merge_ring_states(level[idx], level[idx + 1]))
                else:
                    next_level.append(level[idx])
            level = next_level
        return level[0]

    def reduce_batch(
        self, samples: Sequence[NormalizedPowderSample], rule: DairyRuleVersion
    ) -> TowerReductionOutput:
        """Statelessly reduce a batch across upper, middle, and lower tower rings."""
        grouped: dict[str, list[NormalizedPowderSample]] = {z: [] for z in _RING_ZONES}
        for s in samples:
            if s.ring_zone in grouped:
                grouped[s.ring_zone].append(s)
        states = {
            z: self._binary_tree_fold(z, rule.rule_version, grouped[z]) for z in _RING_ZONES
        }
        return self._build_output(rule.rule_version, states)

    def merge_outputs(
        self, outputs: Sequence[TowerReductionOutput], rule: DairyRuleVersion
    ) -> TowerReductionOutput:
        """Combine multiple sharded or micro-batch reduction outputs deterministically."""
        merged = {z: _empty_ring_state(z, rule.rule_version) for z in _RING_ZONES}
        for out in outputs:
            for z in _RING_ZONES:
                merged[z] = self.merge_ring_states(merged[z], out.ring_states[z])
        return self._build_output(rule.rule_version, merged)

    def apply_streaming_shard(
        self, batch_key: str, samples: Sequence[NormalizedPowderSample], rule: DairyRuleVersion
    ) -> TowerReductionOutput:
        """Merge a new micro-batch into bounded streaming ring state."""
        if rule.rule_version != self._rule_version:
            self.reset_for_rule(rule)
        shard_out = self.reduce_batch(samples, rule)
        for z in _RING_ZONES:
            self._ring_states[z] = self.merge_ring_states(
                self._ring_states[z], shard_out.ring_states[z]
            )
        self._recent_shard_states.append((batch_key, dict(shard_out.ring_states)))
        return self._build_output(rule.rule_version, self._ring_states)

    def retract_shard(
        self, batch_key: str, shard_samples: Sequence[NormalizedPowderSample], rule: DairyRuleVersion
    ) -> RetractionResult:
        """Exact inverse retraction of a previously committed late shard."""
        if rule.rule_version != self._rule_version:
            raise ValueError(
                f"Cannot retract under rule v{rule.rule_version}; active is v{self._rule_version}"
            )
        shard_out = self.reduce_batch(shard_samples, rule)
        retracted_total = 0
        for z in _RING_ZONES:
            cur, rem = self._ring_states[z], shard_out.ring_states[z]
            if rem.count == 0:
                continue
            if rem.count > cur.count:
                raise ValueError(f"Retraction count exceeds state for ring {z}")
            retracted_total += rem.count
            m_mean, m_ssq = _retract_mean_ssq(
                cur.count, cur.moisture_mean_dd, cur.moisture_ssq_dd,
                rem.count, rem.moisture_mean_dd, rem.moisture_ssq_dd,
            )
            nm_mean, nm_ssq = _retract_mean_ssq(
                cur.count, cur.norm_moisture_mean_dd, cur.norm_moisture_ssq_dd,
                rem.count, rem.norm_moisture_mean_dd, rem.norm_moisture_ssq_dd,
            )
            e_mean, _ = _retract_mean_ssq(
                cur.count, cur.enthalpy_mean_dd, _ZERO_DD, rem.count, rem.enthalpy_mean_dd, _ZERO_DD
            )
            self._ring_states[z] = RingAccumulatorState(
                z, cur.rule_version, cur.count - rem.count,
                m_mean, m_ssq, nm_mean, nm_ssq, e_mean,
                _dd_sub(cur.exhaust_delta_sum_dd, rem.exhaust_delta_sum_dd),
                _dd_sub(cur.speck_sum_dd, rem.speck_sum_dd),
            )
        return RetractionResult(
            batch_key, rule.rule_version, retracted_total,
            self._build_output(rule.rule_version, self._ring_states),
        )

    def current_output(self) -> TowerReductionOutput:
        """Return a snapshot view of the bounded streaming tower state."""
        return self._build_output(self._rule_version, self._ring_states)

    def _build_output(
        self, rule_version: int, states: dict[str, RingAccumulatorState]
    ) -> TowerReductionOutput:
        summaries = {z: states[z].to_summary() for z in _RING_ZONES}
        return TowerReductionOutput(
            rule_version=rule_version,
            total_valid_count=sum(states[z].count for z in _RING_ZONES),
            ring_states=dict(states),
            ring_summaries=summaries,
        )
