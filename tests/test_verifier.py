"""Retrospective verifier: does hindsight actually buy anything, and is it safe?

Two properties matter more than the rest.

An OVERTURN *suppresses* an alert, so a wrong one is a missed alert - the
dangerous direction. It must therefore need real, established evidence, never a
single adult-shaped box.

And the verdict that must not be conflated with any other is INCONCLUSIVE versus
SCENE_DEGRADED. The first still notifies (marked unverified); the second clears
the episode and routes to camera health. Tests assert they diverge rather than
trusting the code to keep them apart.
"""

from __future__ import annotations

import numpy as np
import pytest

from nannycam.capture.ring_buffer import FrameRingBuffer
from nannycam.isolation.ladder import VerificationOutcome
from nannycam.isolation.verifier import RetrospectiveVerifier
from nannycam.types import Detection, Frame

FPS = 5.0


def readable(seed=0, size=(180, 320)):
    """A frame with real image content.

    Flat colour has zero contrast and is correctly judged unreadable, so a
    fixture built from np.full would make every verdict SCENE_DEGRADED and
    quietly test nothing.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(40, 220, (*size, 3), dtype=np.uint8)


def unreadable(size=(180, 320)):
    """Near-black and flat: no luminance, no contrast."""
    return np.full((*size, 3), 2, dtype=np.uint8)


def make_buffer(n_frames, dark=False, fps=FPS, seconds=600):
    """A buffer covering 0 .. n/fps seconds, readable unless asked otherwise."""
    buffer = FrameRingBuffer(seconds=seconds, fps=fps, jpeg_quality=None)
    for i in range(n_frames):
        bgr = unreadable() if dark else readable(seed=i)
        buffer.append(Frame(index=i, timestamp=i / fps, bgr=bgr))
    return buffer


def adult(conf=0.9):
    return Detection(class_name="adult", confidence=conf, x1=0, y1=0, x2=40, y2=40)


def child(conf=0.9):
    return Detection(class_name="child", confidence=conf, x1=100, y1=100, x2=130, y2=130)


class ScriptedDetector:
    """Returns detections by frame index, so a scenario reads as a timeline."""

    def __init__(self, script):
        self.script = script

    def detect(self, frame):
        return list(self.script.get(frame.index, []))


def child_only(n):
    return {i: [child()] for i in range(n)}


def with_adult(n, frames):
    script = child_only(n)
    for i in frames:
        script[i] = [child(), adult()]
    return script


class TestPass:
    def test_genuine_isolation_is_confirmed(self):
        n = 200
        v = RetrospectiveVerifier(ScriptedDetector(child_only(n)))
        result = v.verify(make_buffer(n), 0.0, 39.0)
        assert result.outcome is VerificationOutcome.PASS
        assert result.frames_examined > 0

    def test_an_empty_room_is_not_an_adult(self):
        n = 200
        v = RetrospectiveVerifier(ScriptedDetector({}))
        assert v.verify(make_buffer(n), 0.0, 39.0).outcome is VerificationOutcome.PASS


class TestOverturn:
    def test_a_sustained_adult_overturns(self):
        n = 200
        script = with_adult(n, range(0, 120))
        v = RetrospectiveVerifier(ScriptedDetector(script))
        result = v.verify(make_buffer(n), 0.0, 39.0)
        assert result.outcome is VerificationOutcome.OVERTURN
        assert result.adult_found_forward is True

    def test_a_single_adult_frame_does_not_overturn(self):
        """A wrong OVERTURN is a missed alert. One box is not evidence."""
        n = 200
        v = RetrospectiveVerifier(ScriptedDetector(with_adult(n, [60])))
        assert v.verify(make_buffer(n), 0.0, 39.0).outcome is VerificationOutcome.PASS

    def test_a_brief_flicker_does_not_overturn(self):
        n = 200
        v = RetrospectiveVerifier(ScriptedDetector(with_adult(n, [40, 41, 90, 91, 92])))
        assert v.verify(make_buffer(n), 0.0, 39.0).outcome is VerificationOutcome.PASS


class TestHindsight:
    def test_an_adult_arriving_late_is_caught_backwards(self):
        """The whole reason this component exists.

        An adult who appears in the last few seconds cannot establish presence
        in a forward pass: the estimator's trailing window never fills before
        the footage runs out, so the live path misses them however well it is
        tuned. Read in reverse those same frames come first, and the adult is
        established immediately.

        The arrival has to be genuinely late for this to be hindsight rather
        than luck. Appearing with twelve seconds to spare is found forwards too,
        which tests nothing about reading backwards.
        """
        n = 200
        v = RetrospectiveVerifier(ScriptedDetector(with_adult(n, range(176, 200))))
        result = v.verify(make_buffer(n), 0.0, 39.0)
        assert result.outcome is VerificationOutcome.OVERTURN
        assert result.hindsight_only is True
        assert any("reverse pass" in note for note in result.notes)

    def test_an_early_adult_is_caught_forwards(self):
        n = 200
        v = RetrospectiveVerifier(ScriptedDetector(with_adult(n, range(0, 80))))
        result = v.verify(make_buffer(n), 0.0, 39.0)
        assert result.adult_found_forward is True
        assert result.hindsight_only is False

    def test_reverse_pass_uses_a_fresh_estimator(self):
        """A reused estimator would carry the forward belief into the reverse."""
        n = 200
        v = RetrospectiveVerifier(ScriptedDetector(child_only(n)))
        assert v.verify(make_buffer(n), 0.0, 39.0).adult_found_backward is False


class TestInconclusive:
    def test_a_partial_window_is_inconclusive(self):
        """Half the evidence supports a hedge, not a conclusion."""
        buffer = make_buffer(50, seconds=10)
        v = RetrospectiveVerifier(ScriptedDetector(child_only(50)))
        result = v.verify(buffer, 0.0, 600.0)
        assert result.outcome is VerificationOutcome.INCONCLUSIVE
        assert any("does not span" in note for note in result.notes)

    def test_too_few_frames_is_inconclusive(self):
        n = 200
        v = RetrospectiveVerifier(ScriptedDetector(child_only(n)), min_frames=15)
        result = v.verify(make_buffer(n), 0.0, 1.0)
        assert result.outcome is VerificationOutcome.INCONCLUSIVE
        assert result.frames_examined < 15

    def test_an_empty_buffer_is_inconclusive_not_a_pass(self):
        v = RetrospectiveVerifier(ScriptedDetector({}))
        empty = FrameRingBuffer(seconds=600, fps=FPS, jpeg_quality=None)
        assert v.verify(empty, 0.0, 10.0).outcome is VerificationOutcome.INCONCLUSIVE


class TestSceneDegraded:
    def test_an_unreadable_window_is_degraded_not_a_pass(self):
        """Credit accrued on unreadable frames rests on nothing."""
        n = 200
        buffer = make_buffer(n, dark=True)   # near-black: no contrast, no luminance
        v = RetrospectiveVerifier(ScriptedDetector(child_only(n)))
        assert v.verify(buffer, 0.0, 39.0).outcome is VerificationOutcome.SCENE_DEGRADED

    def test_a_few_bad_frames_do_not_condemn_the_window(self):
        n = 200
        buffer = FrameRingBuffer(seconds=600, fps=FPS, jpeg_quality=None)
        for i in range(n):
            bgr = unreadable() if i % 10 == 0 else readable(seed=i)
            buffer.append(Frame(index=i, timestamp=i / FPS, bgr=bgr))
        v = RetrospectiveVerifier(ScriptedDetector(child_only(n)))
        result = v.verify(buffer, 0.0, 39.0)
        assert result.outcome is VerificationOutcome.PASS
        assert 0.0 < result.degraded_fraction < 0.5

    def test_degraded_outranks_a_findable_adult(self):
        """If the frames cannot be trusted, neither can what was found in them."""
        n = 200
        buffer = make_buffer(n, dark=True)
        v = RetrospectiveVerifier(ScriptedDetector(with_adult(n, range(0, 150))))
        assert v.verify(buffer, 0.0, 39.0).outcome is VerificationOutcome.SCENE_DEGRADED


class TestOutcomesStayDistinct:
    def test_inconclusive_and_degraded_are_different_verdicts(self):
        n = 200
        script = child_only(n)
        partial = RetrospectiveVerifier(ScriptedDetector(script)).verify(
            make_buffer(50, seconds=10), 0.0, 600.0
        )
        dark = RetrospectiveVerifier(ScriptedDetector(script)).verify(
            make_buffer(n, dark=True), 0.0, 39.0
        )
        assert partial.outcome is VerificationOutcome.INCONCLUSIVE
        assert dark.outcome is VerificationOutcome.SCENE_DEGRADED
        assert partial.outcome != dark.outcome

    def test_every_outcome_carries_an_explanation(self):
        n = 200
        cases = [
            RetrospectiveVerifier(ScriptedDetector(child_only(n))).verify(
                make_buffer(n), 0.0, 39.0),
            RetrospectiveVerifier(ScriptedDetector(with_adult(n, range(0, 120)))).verify(
                make_buffer(n), 0.0, 39.0),
            RetrospectiveVerifier(ScriptedDetector(child_only(n))).verify(
                make_buffer(50, seconds=10), 0.0, 600.0),
            RetrospectiveVerifier(ScriptedDetector(child_only(n))).verify(
                make_buffer(n, dark=True), 0.0, 39.0),
        ]
        assert {c.outcome for c in cases} == set(VerificationOutcome)
        assert all(c.notes for c in cases)


class TestLadderIntegration:
    """The verdicts must drive the policy the way the spec says."""

    def test_overturn_demotes_and_logs_a_near_miss(self):
        from nannycam.isolation.accumulator import IsolationStage, IsolationStatus, StageEvent
        from nannycam.isolation.ladder import EscalationLadder

        ladder = EscalationLadder()
        ladder.observe(IsolationStatus(
            timestamp=60.0, credit_seconds=60.0, stage=IsolationStage.PROBABLE,
            accruing=True, frozen=False,
            events=(StageEvent(IsolationStage.PROBABLE, 60.0, 60.0),),
        ))
        n = 200
        result = RetrospectiveVerifier(
            ScriptedDetector(with_adult(n, range(0, 120)))
        ).verify(make_buffer(n), 0.0, 39.0)
        outcome = ladder.record_verification(result.outcome)
        assert outcome.near_miss is True
        assert outcome.alerts == ()

    def test_degraded_clears_credit_and_routes_to_camera_health(self):
        from nannycam.isolation.accumulator import IsolationStage, IsolationStatus, StageEvent
        from nannycam.isolation.ladder import EscalationLadder

        ladder = EscalationLadder()
        ladder.observe(IsolationStatus(
            timestamp=60.0, credit_seconds=60.0, stage=IsolationStage.PROBABLE,
            accruing=True, frozen=False,
            events=(StageEvent(IsolationStage.PROBABLE, 60.0, 60.0),),
        ))
        n = 200
        result = RetrospectiveVerifier(
            ScriptedDetector(child_only(n))
        ).verify(make_buffer(n, dark=True), 0.0, 39.0)
        outcome = ladder.record_verification(result.outcome)
        assert outcome.camera_health is True
        assert outcome.credit_override == 0.0
