"""Scene health: does the UNKNOWN gate fire when it should, and stay quiet otherwise?

The two failure directions are not symmetric. Failing to raise UNKNOWN on a
scene we cannot read manufactures a false isolation alert. Raising it on a scene
we *can* read suppresses a real one, and suppression is the worse failure. So
most of these tests are about not firing - above all on an empty room and on a
child alone, which are legitimate scenes and precisely the states the product
exists to detect.

The real-footage tests at the bottom assert what was measured rather than what
was hoped for, including the limitation that pixel statistics cannot separate
our one known-degraded clip from working footage.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from nannycam.isolation.scene import SceneHealthAssessor, SceneMetrics, measure
from nannycam.types import Detection


def det(conf):
    return Detection(class_name="adult", confidence=conf, x1=0, y1=0, x2=10, y2=10)


def healthy_metrics(**overrides):
    base = SceneMetrics(
        clipped_fraction=0.005,
        rms_contrast=0.25,
        blur_variance=500.0,
        mean_luminance=130.0,
        detection_count=2,
        mean_confidence=0.75,
    )
    return replace(base, **overrides)


def warm_up(assessor, n=250, count=2, confidence=0.75):
    """Establish both the count baseline and a healthy confidence window."""
    for _ in range(n):
        assessor.assess(healthy_metrics(detection_count=count, mean_confidence=confidence))


def soak(assessor, n=120, **overrides):
    """Feed a sustained condition and return the final verdict."""
    verdict = None
    for _ in range(n):
        verdict = assessor.assess(healthy_metrics(**overrides))
    return verdict


class TestMeasure:
    def test_uniform_frame_has_no_contrast(self):
        m = measure(np.full((240, 320, 3), 128, dtype=np.uint8))
        assert m.rms_contrast == pytest.approx(0.0, abs=1e-6)
        assert m.blur_variance == pytest.approx(0.0, abs=1e-6)
        assert m.mean_luminance == pytest.approx(128.0, abs=1.0)

    def test_black_frame_is_clipped_and_dark(self):
        m = measure(np.zeros((240, 320, 3), dtype=np.uint8))
        assert m.clipped_fraction == pytest.approx(1.0)
        assert m.mean_luminance == pytest.approx(0.0)

    def test_no_detections_reports_no_confidence(self):
        m = measure(np.full((240, 320, 3), 128, dtype=np.uint8))
        assert m.detection_count == 0
        assert m.mean_confidence is None

    def test_detections_are_summarised(self):
        m = measure(np.full((240, 320, 3), 128, dtype=np.uint8), [det(0.6), det(0.8)])
        assert m.detection_count == 2
        assert m.mean_confidence == pytest.approx(0.7)

    def test_downscaling_does_not_change_the_statistics(self):
        rng = np.random.default_rng(0)
        small = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
        large = np.repeat(np.repeat(small, 3, axis=0), 3, axis=1)
        assert measure(large).rms_contrast == pytest.approx(
            measure(small).rms_contrast, abs=0.03
        )


class TestScenesThatMustNotBeFlagged:
    def test_ordinary_scene_passes(self):
        assert SceneHealthAssessor().assess(healthy_metrics()).healthy is True

    def test_empty_room_is_healthy(self):
        """An empty room is legitimate, not degraded."""
        a = SceneHealthAssessor()
        warm_up(a)
        assert a.assess(healthy_metrics(detection_count=0, mean_confidence=None)).healthy is True

    def test_child_alone_is_healthy(self):
        """The state the product exists to detect must never read as UNKNOWN."""
        a = SceneHealthAssessor()
        warm_up(a, count=3)
        assert a.assess(healthy_metrics(detection_count=1, mean_confidence=0.8)).healthy is True

    def test_sustained_empty_room_stays_healthy(self):
        """No detections means no confidence to judge - it must abstain, not fire."""
        a = SceneHealthAssessor()
        warm_up(a, count=1)
        assert soak(a, 300, detection_count=0, mean_confidence=None).healthy is True

    def test_one_soft_signal_is_not_enough(self):
        a = SceneHealthAssessor()
        warm_up(a)
        assert soak(a, 200, mean_confidence=0.3).healthy is True


class TestExtremeGuards:
    """Catastrophes: a lens cap, darkness, a blown-out window. Any one suffices."""

    def test_no_contrast_is_degraded(self):
        v = SceneHealthAssessor().assess(healthy_metrics(rms_contrast=0.05))
        assert v.healthy is False
        assert any("contrast" in r for r in v.reasons)

    def test_darkness_is_degraded(self):
        v = SceneHealthAssessor().assess(healthy_metrics(mean_luminance=5.0))
        assert v.healthy is False
        assert any("luminance" in r for r in v.reasons)

    def test_heavy_clipping_is_degraded(self):
        assert SceneHealthAssessor().assess(healthy_metrics(clipped_fraction=0.4)).healthy is False

    def test_extreme_blur_is_degraded(self):
        assert SceneHealthAssessor().assess(healthy_metrics(blur_variance=5.0)).healthy is False

    def test_fires_without_any_baseline(self):
        """Cold start still has a backstop; that is this tier's whole purpose."""
        a = SceneHealthAssessor()
        assert a.baseline_ready is False
        assert a.assess(healthy_metrics(rms_contrast=0.05)).healthy is False

    def test_one_guard_alone_is_sufficient(self):
        v = SceneHealthAssessor().assess(healthy_metrics(rms_contrast=0.05))
        assert v.healthy is False
        assert len(v.reasons) == 1


class TestWindowedConfidence:
    """Confidence is an aggregate, because per-frame it does not separate."""

    def test_window_abstains_until_it_fills(self):
        a = SceneHealthAssessor(min_confidence_samples=30)
        a.assess(healthy_metrics(mean_confidence=0.2))
        assert a.windowed_confidence is None

    def test_window_reports_the_median(self):
        a = SceneHealthAssessor(min_confidence_samples=30)
        soak(a, 60, mean_confidence=0.7)
        assert a.windowed_confidence == pytest.approx(0.7, abs=0.01)

    def test_a_single_bad_frame_does_not_move_it(self):
        """The point of the median. One low frame is not a collapse."""
        a = SceneHealthAssessor()
        soak(a, 120, mean_confidence=0.8)
        a.assess(healthy_metrics(mean_confidence=0.1))
        assert a.windowed_confidence == pytest.approx(0.8, abs=0.01)

    def test_sustained_decline_does_move_it(self):
        a = SceneHealthAssessor()
        soak(a, 120, mean_confidence=0.8)
        soak(a, 120, mean_confidence=0.3)
        assert a.windowed_confidence == pytest.approx(0.3, abs=0.01)

    def test_reported_on_every_verdict_even_when_healthy(self):
        """The pilot needs the distribution, not just the firings."""
        a = SceneHealthAssessor()
        v = soak(a, 120, mean_confidence=0.8)
        assert v.healthy is True
        assert v.windowed_confidence == pytest.approx(0.8, abs=0.01)

    def test_default_threshold_does_not_fire_on_current_footage(self):
        """Deliberate: with one degraded clip, a firing threshold would be a guess.

        The degraded clip's windowed median is ~0.61 and the default floor sits
        below it, so the signal is measured and logged but never acts until the
        pilot supplies a distribution to set it against.
        """
        a = SceneHealthAssessor()
        assert a.min_windowed_confidence < 0.61
        assert soak(a, 200, mean_confidence=0.61).healthy is True


class TestRelativeSignals:
    def test_two_soft_signals_together_are_degraded(self):
        a = SceneHealthAssessor(min_windowed_confidence=0.55)
        warm_up(a, count=5)
        v = soak(a, 200, detection_count=1, mean_confidence=0.3)
        assert v.healthy is False
        assert len(v.reasons) >= 2

    def test_relative_signal_needs_a_baseline(self):
        a = SceneHealthAssessor()
        v = a.assess(healthy_metrics(detection_count=0, mean_confidence=0.3))
        assert v.healthy is True
        assert v.baseline_ready is False

    def test_count_is_judged_against_this_camera_only(self):
        """A camera that normally sees one person is not degraded by seeing one."""
        quiet = SceneHealthAssessor(min_windowed_confidence=0.55)
        warm_up(quiet, count=1)
        assert soak(quiet, 200, detection_count=1, mean_confidence=0.3).healthy is True

        busy = SceneHealthAssessor(min_windowed_confidence=0.55)
        warm_up(busy, count=6)
        assert soak(busy, 200, detection_count=1, mean_confidence=0.3).healthy is False


class TestBaselineDoesNotLearnBadFrames:
    def test_degraded_frames_do_not_enter_the_count_baseline(self):
        """A rolling average would absorb slow failures as normal."""
        a = SceneHealthAssessor()
        warm_up(a, count=6)
        before = a.baseline_count
        soak(a, 500, rms_contrast=0.05, detection_count=0)
        assert a.baseline_count == pytest.approx(before)

    def test_a_camera_that_goes_bad_stays_flagged(self):
        a = SceneHealthAssessor(min_windowed_confidence=0.55)
        warm_up(a, count=6)
        soak(a, 200, detection_count=1, mean_confidence=0.3)
        steady = [
            a.assess(healthy_metrics(detection_count=1, mean_confidence=0.3)).healthy
            for _ in range(200)
        ]
        assert not any(steady), "a persistently bad camera must not drift back to healthy"

    def test_confidence_window_still_tracks_bad_frames(self):
        """Unlike the count baseline, the window must see declines to detect one."""
        a = SceneHealthAssessor()
        warm_up(a)
        soak(a, 120, mean_confidence=0.2)
        assert a.windowed_confidence == pytest.approx(0.2, abs=0.01)

    def test_reset_clears_everything(self):
        a = SceneHealthAssessor()
        warm_up(a)
        assert a.baseline_ready is True
        a.reset()
        assert a.baseline_ready is False
        assert a.windowed_confidence is None


class TestRealFootage:
    """Against the actual clips, because thresholds must answer to measurement."""

    @staticmethod
    def _sample(path, count=20):
        cv2 = pytest.importorskip("cv2")
        cap = cv2.VideoCapture(str(path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        for i in range(0, total, max(1, total // count)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
        cap.release()
        return frames

    def _clip(self, needle):
        from model_training import config

        for c in config.ISOLATION_EVAL_CLIPS:
            if needle in Path(c).stem and Path(c).is_file():
                return Path(c)
        pytest.skip(f"clip matching {needle!r} not available")

    def test_no_working_clip_is_flagged(self):
        """The costly error: flagging a readable scene suppresses real alerts."""
        for needle in ("worlds_best_manny", "daycare_cctv", "baby_cam_yesterday"):
            frames = self._sample(self._clip(needle))
            if not frames:
                continue
            a = SceneHealthAssessor()
            assert all(a.assess(measure(f)).healthy for f in frames), f"{needle} wrongly flagged"

    def test_pixel_stats_do_not_catch_the_degraded_clip(self):
        """Documents the measured limitation instead of hiding it.

        m2-res_640p is the clip where the detector finds roughly 20% of the
        people present. Its contrast range (0.116-0.197) overlaps a working
        clip's (0.174-0.177), so any contrast threshold catching it would flag
        that working clip too. Asserted so the gap cannot be quietly closed by
        tuning a constant until a test goes green.
        """
        frames = self._sample(self._clip("m2-res_640p"))
        assert frames, "no frames decoded"
        a = SceneHealthAssessor()
        assert all(a.assess(measure(f)).healthy for f in frames)

    def test_detector_confidence_does_separate_the_degraded_clip(self):
        """The signal that works - as an aggregate, which is why it is windowed."""
        from nannycam.detect import PersonBabyDetector, registry
        from nannycam.types import Frame

        choice = registry.by_key("v7f11")
        if choice is None or not choice.exists:
            pytest.skip("v7f11 checkpoint not available")
        detector = PersonBabyDetector(str(choice.path), confidence_threshold=0.35, device="cpu")

        medians = {}
        for needle in ("m2-res_640p", "worlds_best_manny"):
            per_frame = []
            for i, frame in enumerate(self._sample(self._clip(needle), count=25)):
                dets = detector.detect(Frame(index=i, timestamp=float(i), bgr=frame))
                if dets:
                    per_frame.append(float(np.mean([d.confidence for d in dets])))
            if per_frame:
                medians[needle] = float(np.median(per_frame))

        if len(medians) < 2:
            pytest.skip("not enough clips decoded")
        assert medians["m2-res_640p"] < medians["worlds_best_manny"] - 0.1
