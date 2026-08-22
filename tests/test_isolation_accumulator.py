"""Isolation accumulator: does credit behave the way the product needs?

The arithmetic is easy; the judgements are not. These tests pin the judgements:
that a transit is not supervision, that a camera which cannot see must neither
accrue nor discard, and that a gap in the stream is a gap in evidence.
"""

from __future__ import annotations

import pytest

from nannycam.isolation.accumulator import (
    IsolationAccumulator,
    IsolationStage,
)
from nannycam.isolation.evidence import AdultState

FPS = 5.0
DT = 1.0 / FPS

ABSENT = AdultState.ABSENT
PRESENT = AdultState.PRESENT
UNKNOWN = AdultState.UNKNOWN


def run(acc, seconds, state, child=True, start=0.0):
    """Feed a steady stretch of samples; return the last status."""
    status = None
    for i in range(1, int(seconds * FPS) + 1):
        status = acc.update(start + i * DT, state, child)
    return status


class TestAccrual:
    def test_starts_at_zero(self):
        assert IsolationAccumulator().credit_seconds == 0.0

    def test_alone_accrues_real_time(self):
        acc = IsolationAccumulator()
        status = run(acc, 30.0, ABSENT)
        assert status.credit_seconds == pytest.approx(30.0, abs=0.25)
        assert status.accruing is True

    def test_credit_is_clamped(self):
        """A long genuine episode must not bank hours that take minutes to burn."""
        acc = IsolationAccumulator(escalated_seconds=600.0, headroom=1.5)
        run(acc, 1200.0, ABSENT)
        assert acc.credit_seconds == pytest.approx(900.0, abs=1.0)

    def test_no_child_no_accrual(self):
        acc = IsolationAccumulator()
        status = run(acc, 20.0, ABSENT, child=False)
        assert status.credit_seconds == 0.0
        assert status.frozen is True


class TestDecay:
    def test_adult_presence_decays_at_k(self):
        """K=6: ten seconds of adult presence erases sixty of credit."""
        acc = IsolationAccumulator(decay_k=6.0)
        run(acc, 100.0, ABSENT)
        before = acc.credit_seconds
        run(acc, 10.0, PRESENT, start=100.0)
        assert before - acc.credit_seconds == pytest.approx(60.0, abs=1.0)

    def test_transit_is_not_supervision(self):
        """The central product judgement.

        A three-second walk through frame erases eighteen seconds, not four
        minutes. A hard reset would treat a glance and an hour of attentive care
        as identical, which is the behaviour this class exists to remove.
        """
        acc = IsolationAccumulator(decay_k=6.0)
        run(acc, 240.0, ABSENT)
        assert acc.credit_seconds == pytest.approx(240.0, abs=0.5)
        run(acc, 3.0, PRESENT, start=240.0)
        assert acc.credit_seconds == pytest.approx(222.0, abs=1.0)

    def test_attentive_care_still_clears_quickly(self):
        """Decay must not be so gentle that real supervision fails to clear."""
        acc = IsolationAccumulator(decay_k=6.0)
        run(acc, 120.0, ABSENT)
        run(acc, 25.0, PRESENT, start=120.0)
        assert acc.credit_seconds == 0.0

    def test_credit_never_goes_negative(self):
        acc = IsolationAccumulator()
        run(acc, 5.0, ABSENT)
        run(acc, 60.0, PRESENT, start=5.0)
        assert acc.credit_seconds == 0.0


class TestUnknownFreezes:
    def test_unknown_neither_accrues_nor_decays(self):
        acc = IsolationAccumulator()
        run(acc, 60.0, ABSENT)
        held = acc.credit_seconds
        status = run(acc, 120.0, UNKNOWN, start=60.0)
        assert acc.credit_seconds == pytest.approx(held, abs=0.01)
        assert status.frozen is True
        assert status.accruing is False

    def test_blind_camera_cannot_invent_an_alert(self):
        """The rule that must never be relaxed: UNKNOWN never becomes ALONE."""
        acc = IsolationAccumulator()
        status = run(acc, 600.0, UNKNOWN)
        assert acc.credit_seconds == 0.0
        assert status.stage is IsolationStage.IDLE

    def test_blind_camera_cannot_erase_a_real_episode(self):
        acc = IsolationAccumulator()
        run(acc, 150.0, ABSENT)
        assert acc.stage is IsolationStage.CONFIRMED
        run(acc, 300.0, UNKNOWN, start=150.0)
        assert acc.stage is IsolationStage.CONFIRMED


class TestChildLeaving:
    def test_child_gone_past_grace_ends_the_episode(self):
        acc = IsolationAccumulator(child_absent_grace_seconds=30.0)
        run(acc, 100.0, ABSENT)
        run(acc, 45.0, ABSENT, child=False, start=100.0)
        assert acc.credit_seconds == 0.0

    def test_brief_child_dropout_does_not_end_it(self):
        """A detection gap is not the child leaving. Freeze, do not discard."""
        acc = IsolationAccumulator(child_absent_grace_seconds=30.0)
        run(acc, 100.0, ABSENT)
        held = acc.credit_seconds
        run(acc, 5.0, ABSENT, child=False, start=100.0)
        assert acc.credit_seconds == pytest.approx(held, abs=0.01)


class TestStreamDiscontinuity:
    def test_long_gap_does_not_bank_the_outage(self):
        """A dropped RTSP connection must not return as five minutes of isolation."""
        acc = IsolationAccumulator(max_sample_gap_seconds=2.0)
        run(acc, 10.0, ABSENT)
        held = acc.credit_seconds
        status = acc.update(310.0, ABSENT, True)
        assert status.discontinuity is True
        assert status.credit_seconds == pytest.approx(held, abs=0.01)
        assert status.stage is IsolationStage.IDLE

    def test_normal_jitter_is_not_a_discontinuity(self):
        acc = IsolationAccumulator(max_sample_gap_seconds=2.0)
        acc.update(1.0, ABSENT, True)
        status = acc.update(2.5, ABSENT, True)
        assert status.discontinuity is False
        assert status.credit_seconds == pytest.approx(1.5, abs=0.01)

    def test_accrual_resumes_normally_after_a_gap(self):
        acc = IsolationAccumulator(max_sample_gap_seconds=2.0)
        acc.update(1.0, ABSENT, True)
        acc.update(310.0, ABSENT, True)
        run(acc, 30.0, ABSENT, start=310.0)
        assert acc.credit_seconds == pytest.approx(30.0, abs=0.5)


class TestLadder:
    def test_rungs_fire_in_order(self):
        acc = IsolationAccumulator()
        seen = []
        for i in range(1, int(130 * FPS) + 1):
            seen += [e.stage for e in acc.update(i * DT, ABSENT, True).events]
        assert seen == [
            IsolationStage.POSSIBLE,
            IsolationStage.PROBABLE,
            IsolationStage.CONFIRMED,
        ]

    def test_each_rung_fires_once_per_episode(self):
        """Credit that dips and recovers is the same episode, not a new alert."""
        acc = IsolationAccumulator(decay_k=6.0)
        fired = []
        for i in range(1, int(70 * FPS) + 1):
            fired += [e.stage for e in acc.update(i * DT, ABSENT, True).events]
        assert fired.count(IsolationStage.POSSIBLE) == 1

        run(acc, 5.0, PRESENT, start=70.0)          # dips below PROBABLE
        again = []
        for i in range(1, int(40 * FPS) + 1):
            again += [e.stage for e in acc.update(75.0 + i * DT, ABSENT, True).events]
        assert IsolationStage.POSSIBLE not in again

    def test_a_new_episode_can_fire_again(self):
        acc = IsolationAccumulator(decay_k=6.0)
        run(acc, 20.0, ABSENT)
        run(acc, 30.0, PRESENT, start=20.0)         # credit to zero: episode over
        assert acc.credit_seconds == 0.0
        fired = []
        for i in range(1, int(20 * FPS) + 1):
            fired += [e.stage for e in acc.update(50.0 + i * DT, ABSENT, True).events]
        assert IsolationStage.POSSIBLE in fired

    def test_stage_reflects_credit(self):
        acc = IsolationAccumulator()
        assert acc.stage is IsolationStage.IDLE
        run(acc, 20.0, ABSENT)
        assert acc.stage is IsolationStage.POSSIBLE
        run(acc, 45.0, ABSENT, start=20.0)
        assert acc.stage is IsolationStage.PROBABLE
        run(acc, 65.0, ABSENT, start=65.0)
        assert acc.stage is IsolationStage.CONFIRMED


class TestConfiguration:
    def test_unordered_ladder_is_rejected(self):
        with pytest.raises(ValueError, match="strictly increase"):
            IsolationAccumulator(probable_seconds=60.0, confirmed_seconds=30.0)

    def test_non_positive_gap_is_rejected(self):
        with pytest.raises(ValueError, match="max_sample_gap_seconds"):
            IsolationAccumulator(max_sample_gap_seconds=0.0)

    def test_reset_clears_everything(self):
        acc = IsolationAccumulator()
        run(acc, 150.0, ABSENT)
        acc.reset()
        assert acc.credit_seconds == 0.0
        assert acc.stage is IsolationStage.IDLE
