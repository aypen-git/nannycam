"""One bad frame must never reset the count, in either class, on the real path.

Every case drives the whole IsolationPipeline rather than one component, because
the original bug lived in the wiring: each part can be right and the alert still
never fire.
"""

from __future__ import annotations

import numpy as np
import pytest

from nannycam.isolation.accumulator import IsolationAccumulator, IsolationStage
from nannycam.isolation.evidence import AdultState
from nannycam.isolation.ladder import VerificationOutcome
from nannycam.isolation.pipeline import IsolationPipeline
from nannycam.isolation.verifier import VerificationResult
from nannycam.types import Detection, Frame

FPS = 5.0
RNG = np.random.default_rng(0)
IMAGE = RNG.integers(40, 220, (90, 160, 3), dtype=np.uint8)

CHILD = Detection("child", 0.8, 100, 50, 120, 80)
ADULT = Detection("adult", 0.8, 10, 10, 50, 85)


class Script:
    """Detector whose output is a function of the frame index."""

    def __init__(self, fn):
        self.fn = fn

    def detect(self, frame):
        return list(self.fn(frame.index))


def make(fn, verifier=None, **acc):
    thresholds = dict(possible_seconds=5, probable_seconds=20, confirmed_seconds=60,
                      escalated_seconds=120) | acc
    return IsolationPipeline(
        Script(fn), verifier=verifier, fps=FPS, buffer_seconds=60,
        async_verification=False, jpeg_quality=None,
        accumulator=IsolationAccumulator(**thresholds),
    )


def drive(pipe, seconds, start=0):
    outs = []
    for i in range(start, start + int(seconds * FPS)):
        outs.append(pipe.process(Frame(i, i / FPS, IMAGE)))
    return outs


def alerts(outs):
    return [a for o in outs for a in o.alerts]


def first_alert_time(fn, seconds=140):
    got = alerts(drive(make(fn), seconds))
    return got[0].timestamp if got else None


CLEAN = first_alert_time(lambda i: [CHILD])


def test_clean_run_alerts():
    # 10 s to establish that no adult is present, then 60 s of credit.
    assert CLEAN == pytest.approx(70, abs=1.5)


@pytest.mark.parametrize("bad_frame", [60, 150, 300, 340])
def test_one_false_adult_frame_does_not_delay_the_alert(bad_frame):
    t = first_alert_time(lambda i: [CHILD, ADULT] if i == bad_frame else [CHILD])
    assert t == pytest.approx(CLEAN, abs=0.5)


@pytest.mark.parametrize("bad_frame", [60, 150, 300, 340])
def test_one_missed_child_frame_does_not_delay_the_alert(bad_frame):
    t = first_alert_time(lambda i: [] if i == bad_frame else [CHILD])
    assert t == pytest.approx(CLEAN, abs=0.5)


def test_one_frame_calling_the_child_an_adult_does_not_delay_the_alert():
    mislabelled = Detection("adult", 0.8, CHILD.x1, CHILD.y1, CHILD.x2, CHILD.y2)
    t = first_alert_time(lambda i: [mislabelled] if i == 200 else [CHILD])
    assert t == pytest.approx(CLEAN, abs=0.5)


def test_child_missed_every_other_frame_still_alerts_on_time():
    """A detector with 50% child recall must not halve the clock."""
    t = first_alert_time(lambda i: [CHILD] if i % 2 == 0 else [])
    assert t == pytest.approx(CLEAN, abs=3)


def test_noise_in_both_classes_at_once_still_alerts():
    rng = np.random.default_rng(3)
    drop, ghost = rng.random(2000) < 0.35, rng.random(2000) < 0.04

    def fn(i):
        out = [] if drop[i] else [CHILD]
        return out + ([ADULT] if ghost[i] else [])

    assert first_alert_time(fn) == pytest.approx(CLEAN, abs=15)


def test_a_child_glimpsed_occasionally_does_not_alert():
    """Bridging misses must not turn rare false child boxes into a child."""
    assert first_alert_time(lambda i: [CHILD] if i % 25 == 0 else [], seconds=400) is None


def test_adult_seen_in_two_thirds_of_frames_never_alerts():
    assert first_alert_time(lambda i: [CHILD] + ([ADULT] if i % 3 else []), 400) is None


def test_child_leaving_ends_the_episode():
    pipe = make(lambda i: [CHILD] if i < 40 * FPS else [])
    outs = drive(pipe, 100)
    assert not alerts(outs)
    assert outs[-1].credit_seconds == 0


def test_child_who_left_during_a_stream_gap_is_not_remembered_forever():
    """Credit banked before an outage must not survive an empty room after it."""
    pipe = make(lambda i: [CHILD] if i < 250 else [])
    drive(pipe, 50)
    held = pipe.accumulator.credit_seconds
    assert held > 30
    for i in range(250, 250 + int(60 * FPS)):       # back after 100 s, room empty
        pipe.process(Frame(i, i / FPS + 100, IMAGE))
    assert pipe.accumulator.credit_seconds == 0


class FixedVerifier:
    def __init__(self, outcome):
        self.outcome = outcome

    def verify(self, *_):
        return VerificationResult(outcome=self.outcome)


def test_unreadable_verdict_reaches_camera_health():
    """SCENE_DEGRADED clears the credit, so it has to be reported or it is silence."""
    pipe = make(lambda i: [CHILD], verifier=FixedVerifier(VerificationOutcome.SCENE_DEGRADED))
    outs = drive(pipe, 40)
    messages = [a.message for o in outs for a in o.health_alerts]
    assert any("unreadable" in m or "could not be read" in m for m in messages)


def test_overturned_episode_still_alerts_if_the_child_stays_alone():
    pipe = make(lambda i: [CHILD], verifier=FixedVerifier(VerificationOutcome.OVERTURN))
    assert alerts(drive(pipe, 200))


def test_states_are_visible():
    outs = drive(make(lambda i: [CHILD]), 80)
    assert outs[-1].adult_state is AdultState.ABSENT
    assert outs[-1].stage is IsolationStage.CONFIRMED
