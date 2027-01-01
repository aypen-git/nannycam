"""The whole v1 path, with the real components wired together.

Every other suite tests one component against fixtures I wrote for it. This one
is the only place the components have to agree with *each other*, which is where
integration bugs actually live: an ordering mistake, a unit mismatch, a piece
that works alone and starves the next.

Nothing here is mocked except the detector, because a detector is the one thing
a test cannot supply deterministically.
"""

from __future__ import annotations

import numpy as np
import pytest

from nannycam.isolation.accumulator import IsolationAccumulator, IsolationStage
from nannycam.isolation.evidence import AdultState
from nannycam.isolation.health import HealthEventKind
from nannycam.isolation.ladder import AlertConfidence
from nannycam.isolation.pipeline import IsolationPipeline
from nannycam.isolation.verifier import RetrospectiveVerifier
from nannycam.types import Detection, Frame

FPS = 5.0


def readable(seed=0, size=(180, 320)):
    rng = np.random.default_rng(seed)
    return rng.integers(40, 220, (*size, 3), dtype=np.uint8)


def unreadable(size=(180, 320)):
    return np.full((*size, 3), 2, dtype=np.uint8)


def frames(n, dark_from=None):
    for i in range(n):
        bgr = unreadable() if dark_from is not None and i >= dark_from else readable(i)
        yield Frame(index=i, timestamp=i / FPS, bgr=bgr)


def adult(conf=0.9):
    return Detection(class_name="adult", confidence=conf, x1=0, y1=0, x2=40, y2=40)


def child(conf=0.9):
    return Detection(class_name="child", confidence=conf, x1=100, y1=100, x2=130, y2=130)


class Scripted:
    def __init__(self, script):
        self.script = script

    def detect(self, frame):
        return list(self.script(frame.index))


def child_alone(_i):
    return [child()]


def both(_i):
    return [child(), adult()]


def quick_accumulator():
    """Short ladder so a test does not need ten minutes of synthetic footage."""
    return IsolationAccumulator(
        possible_seconds=3.0,
        probable_seconds=6.0,
        confirmed_seconds=10.0,
        escalated_seconds=20.0,
    )


def run(pipeline, n, dark_from=None):
    return list(pipeline.run(frames(n, dark_from=dark_from)))


class TestQuietPath:
    def test_an_attended_child_never_alerts(self):
        with IsolationPipeline(
            Scripted(both), accumulator=quick_accumulator(), async_verification=False
        ) as p:
            outputs = run(p, 300)
        assert not any(o.alerts for o in outputs)
        assert outputs[-1].adult_state is AdultState.PRESENT
        assert outputs[-1].credit_seconds == 0.0

    def test_an_empty_room_never_alerts(self):
        with IsolationPipeline(
            Scripted(lambda i: []), accumulator=quick_accumulator(), async_verification=False
        ) as p:
            outputs = run(p, 300)
        assert not any(o.alerts for o in outputs)

    def test_no_health_alerts_on_a_good_camera(self):
        with IsolationPipeline(
            Scripted(both), accumulator=quick_accumulator(), async_verification=False
        ) as p:
            outputs = run(p, 300)
        assert not any(o.health_alerts for o in outputs)


class TestIsolationPath:
    def test_a_child_left_alone_escalates_and_alerts(self):
        with IsolationPipeline(
            Scripted(child_alone), accumulator=quick_accumulator(), async_verification=False
        ) as p:
            outputs = run(p, 300)

        stages = [o.stage for o in outputs]
        assert IsolationStage.POSSIBLE in stages
        assert IsolationStage.PROBABLE in stages
        assert IsolationStage.CONFIRMED in stages

        alerts = [a for o in outputs for a in o.alerts]
        assert alerts, "a sustained isolation must produce an alert"
        assert alerts[0].tier == 1

    def test_credit_accrues_at_real_time(self):
        with IsolationPipeline(
            Scripted(child_alone), accumulator=quick_accumulator(), async_verification=False
        ) as p:
            outputs = run(p, 150)
        # 30 s of footage, minus the ~20 s the estimator needs to establish ABSENT.
        assert 5.0 < outputs[-1].credit_seconds < 30.0

    def test_an_adult_returning_clears_the_credit(self):
        acc = quick_accumulator()
        p = IsolationPipeline(Scripted(child_alone), accumulator=acc, async_verification=False)
        run(p, 200)
        assert acc.credit_seconds > 0
        p.detector = Scripted(both)
        list(p.run(Frame(index=200 + i, timestamp=(200 + i) / FPS, bgr=readable(i))
                   for i in range(200)))
        assert acc.credit_seconds == 0.0
        p.close()


class TestUnknownGate:
    def test_a_blind_camera_never_alerts(self):
        """The invariant: UNKNOWN never becomes ALONE."""
        with IsolationPipeline(
            Scripted(child_alone), accumulator=quick_accumulator(), async_verification=False
        ) as p:
            outputs = run(p, 400, dark_from=0)
        assert not any(o.alerts for o in outputs)
        assert all(o.adult_state is AdultState.UNKNOWN for o in outputs)
        assert outputs[-1].credit_seconds == 0.0

    def test_a_blind_camera_reports_itself(self):
        """Not silence: the customer hears about the camera instead."""
        with IsolationPipeline(
            Scripted(child_alone),
            accumulator=quick_accumulator(),
            async_verification=False,
        ) as p:
            outputs = run(p, 2000, dark_from=0)
        health = [a for o in outputs for a in o.health_alerts]
        assert any(a.kind is HealthEventKind.UNREADABLE for a in health)

    def test_degradation_mid_episode_freezes_rather_than_clears(self):
        acc = quick_accumulator()
        with IsolationPipeline(
            Scripted(child_alone), accumulator=acc, async_verification=False
        ) as p:
            outputs = run(p, 400, dark_from=200)
        held = outputs[-1].credit_seconds
        assert held > 0, "a camera going blind must not erase an established episode"
        assert outputs[-1].adult_state is AdultState.UNKNOWN


class TestVerificationWiring:
    def test_a_missing_verifier_notifies_unverified(self):
        """Correct degradation, not silent."""
        with IsolationPipeline(
            Scripted(child_alone),
            verifier=None,
            accumulator=quick_accumulator(),
            async_verification=False,
        ) as p:
            outputs = run(p, 300)
        alerts = [a for o in outputs for a in o.alerts]
        assert alerts
        assert all(a.confidence is AlertConfidence.UNVERIFIED for a in alerts)

    def test_a_passing_verifier_marks_the_alert_verified(self):
        with IsolationPipeline(
            Scripted(child_alone),
            verifier=RetrospectiveVerifier(Scripted(child_alone), min_frames=5),
            accumulator=quick_accumulator(),
            async_verification=False,
        ) as p:
            outputs = run(p, 300)
        alerts = [a for o in outputs for a in o.alerts]
        assert alerts
        assert alerts[0].confidence is AlertConfidence.VERIFIED

    def test_an_overturning_verifier_demotes_and_delays(self):
        """The verifier sees an adult the live path's own detector did not.

        Each overturn demotes the episode and logs a near miss, so the alert is
        pushed back rather than sailing through.
        """
        def build(verifier):
            return IsolationPipeline(
                Scripted(child_alone),
                verifier=verifier,
                accumulator=quick_accumulator(),
                async_verification=False,
            )

        with build(RetrospectiveVerifier(Scripted(both), min_frames=5)) as p:
            overturned = run(p, 300)
        with build(None) as p:
            unchecked = run(p, 300)

        assert any("near miss" in note for o in overturned for note in o.notes)
        first = lambda outs: min(
            (a.timestamp for o in outs for a in o.alerts), default=float("inf")
        )
        assert first(overturned) > first(unchecked), "overturning must delay the alert"

    def test_a_persistent_condition_is_not_suppressed_forever(self):
        """The anti-exhaustion guarantee, end to end.

        A verifier that reliably overturns must not silence a condition that
        keeps re-establishing itself. After the cap, the episode surfaces --
        marked unverified, because nothing ever confirmed it.
        """
        with IsolationPipeline(
            Scripted(child_alone),
            verifier=RetrospectiveVerifier(Scripted(both), min_frames=5),
            accumulator=quick_accumulator(),
            async_verification=False,
        ) as p:
            outputs = run(p, 400)
        alerts = [a for o in outputs for a in o.alerts]
        assert alerts, "a persistently alone child must eventually surface"
        assert all(a.confidence is AlertConfidence.UNVERIFIED for a in alerts)

    def test_a_crashing_verifier_does_not_stop_the_pipeline(self):
        class Exploding:
            def verify(self, *args, **kwargs):
                raise RuntimeError("boom")

        with IsolationPipeline(
            Scripted(child_alone),
            verifier=Exploding(),
            accumulator=quick_accumulator(),
            async_verification=True,
        ) as p:
            outputs = run(p, 400)
        assert len(outputs) == 400
        alerts = [a for o in outputs for a in o.alerts]
        assert all(a.confidence is AlertConfidence.UNVERIFIED for a in alerts)

    def test_async_verification_does_not_block_the_loop(self):
        import time

        class Slow:
            def verify(self, *args, **kwargs):
                time.sleep(2.0)
                raise RuntimeError("never mind")

        start = time.perf_counter()
        with IsolationPipeline(
            Scripted(child_alone),
            verifier=Slow(),
            accumulator=quick_accumulator(),
            async_verification=True,
        ) as p:
            run(p, 200)
        assert time.perf_counter() - start < 1.5, "frame loop waited on the verifier"


class TestOrdering:
    def test_scene_health_sees_raw_detections_not_tracked(self):
        """The tracker's stabilisation must not hide detector degradation.

        A class that flickers every frame is exactly what the tracker is built
        to smooth away -- so if the assessor were fed tracked output it would
        see a confident, stable stream and report a healthy detector.
        """
        seen = []

        class Watching:
            def assess(self, metrics):
                seen.append(metrics.mean_confidence)
                from nannycam.isolation.scene import SceneVerdict

                return SceneVerdict(healthy=True, metrics=metrics)

        def flickering(i):
            return [child(conf=0.9 if i % 2 else 0.4)]

        with IsolationPipeline(
            Scripted(flickering),
            scene_assessor=Watching(),
            accumulator=quick_accumulator(),
            async_verification=False,
        ) as p:
            run(p, 40)
        assert min(seen) == pytest.approx(0.4), "assessor was shown smoothed confidences"

    def test_tracked_detections_are_what_reach_the_output(self):
        with IsolationPipeline(
            Scripted(child_alone), accumulator=quick_accumulator(), async_verification=False
        ) as p:
            outputs = run(p, 20)
        assert all(d.track_id is not None for o in outputs for d in o.detections)


class TestTraceability:
    def test_every_frame_carries_its_reasoning(self):
        with IsolationPipeline(
            Scripted(child_alone), accumulator=quick_accumulator(), async_verification=False
        ) as p:
            outputs = run(p, 100)
        last = outputs[-1]
        assert last.timestamp > 0
        assert last.adult_state in set(AdultState)
        assert last.stage in set(IsolationStage)
        assert isinstance(last.credit_seconds, float)

    def test_a_discontinuity_is_recorded(self):
        with IsolationPipeline(
            Scripted(child_alone), accumulator=quick_accumulator(), async_verification=False
        ) as p:
            run(p, 100)
            gap = Frame(index=5000, timestamp=1000.0, bgr=readable(1))
            output = p.process(gap)
        assert any("discontinuity" in note for note in output.notes)
