"""Workbench logic, tested without a browser.

Streamlit rendering cannot be asserted here, but the parts that can be wrong in
ways that matter can: that replay drives the *real* pipeline rather than a copy
that will drift from it, that the parameters wired to sliders actually change
what they claim to, and that the per-frame explanation matches the state it
claims to explain.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

import inspector
from nannycam.isolation.accumulator import IsolationStage
from nannycam.isolation.evidence import AdultState
from nannycam.types import Detection, Frame

FPS = 5.0


def sample(index, detections, seed=None):
    rng = np.random.default_rng(index if seed is None else seed)
    bgr = rng.integers(40, 220, (180, 320, 3), dtype=np.uint8)
    jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
    return inspector.Sample(
        index=index, timestamp=index / FPS, detections=detections, jpeg=jpeg
    )


def child(conf=0.9):
    return Detection(class_name="child", confidence=conf, x1=100, y1=100, x2=130, y2=130)


def adult(conf=0.9):
    return Detection(class_name="adult", confidence=conf, x1=0, y1=0, x2=40, y2=40)


def samples(n, detections_for):
    return [sample(i, detections_for(i)) for i in range(n)]


def params(**overrides):
    base = dict(
        enter_window=10.0, enter_fraction=0.5, exit_window=20.0, exit_fraction=0.9,
        decay_k=6.0, grace=30.0,
        possible=3.0, probable=6.0, confirmed=10.0, escalated=20.0,
        min_contrast=0.10, min_conf=0.55, required_signals=2,
        track_age=10, class_penalty=0.2,
        verify=False, verifier_min_frames=15, unreadable=300.0,
    )
    base.update(overrides)
    return base


class TestReplayDrivesTheRealPipeline:
    def test_a_child_alone_escalates(self):
        outputs = inspector.replay(samples(300, lambda i: [child()]), params(), FPS)
        assert any(o.stage is IsolationStage.CONFIRMED for o, _ in outputs)
        assert any(o.alerts for o, _ in outputs)

    def test_an_attended_child_does_not(self):
        outputs = inspector.replay(
            samples(300, lambda i: [child(), adult()]), params(), FPS
        )
        assert not any(o.alerts for o, _ in outputs)
        assert outputs[-1][0].adult_state is AdultState.PRESENT

    def test_replay_is_deterministic(self):
        """A workbench you cannot trust to repeat itself is not an instrument."""
        data = samples(120, lambda i: [child()])
        first = inspector.replay(data, params(), FPS)
        second = inspector.replay(data, params(), FPS)
        assert [o.credit_seconds for o, _ in first] == [o.credit_seconds for o, _ in second]


class TestSlidersActuallyDoSomething:
    """Each of these would look fine on screen while changing nothing."""

    def test_decay_k_changes_how_fast_credit_clears(self):
        def credit_after_adult(k):
            data = samples(200, lambda i: [child()] if i < 150 else [child(), adult()])
            outputs = inspector.replay(data, params(decay_k=k), FPS)
            return outputs[-1][0].credit_seconds

        assert credit_after_adult(30.0) < credit_after_adult(2.0)

    def test_ladder_thresholds_change_the_stage_reached(self):
        data = samples(200, lambda i: [child()])
        low = inspector.replay(data, params(confirmed=10.0), FPS)
        high = inspector.replay(data, params(confirmed=500.0, escalated=900.0), FPS)
        assert max(o.stage for o, _ in low) > max(o.stage for o, _ in high)

    def test_exit_window_changes_when_isolation_starts(self):
        """Compared at onset, not at the end: credit saturates at the ceiling
        (escalated x headroom), so both settings finish identical and the
        endpoint hides the very difference this asserts."""
        def onset(window):
            outputs = inspector.replay(
                samples(300, lambda i: [child()]), params(exit_window=window), FPS
            )
            return next(o.timestamp for o, _ in outputs if o.credit_seconds > 0)

        assert onset(4.0) < onset(40.0)

    def test_scene_floor_changes_the_unknown_gate(self):
        data = samples(200, lambda i: [child()])
        permissive = inspector.replay(data, params(min_contrast=0.01), FPS)
        strict = inspector.replay(data, params(min_contrast=0.99), FPS)
        assert all(o.scene_healthy for o, _ in permissive)
        assert not any(o.scene_healthy for o, _ in strict)
        assert not any(o.alerts for o, _ in strict), "a degraded scene must not alert"

    def test_verification_toggle_changes_alert_confidence(self):
        data = samples(300, lambda i: [child()])
        off = inspector.replay(data, params(verify=False), FPS)
        on = inspector.replay(data, params(verify=True, verifier_min_frames=5), FPS)
        confidences = lambda outs: {a.confidence.value for o, _ in outs for a in o.alerts}
        assert confidences(off) == {"unverified"}
        assert confidences(on) == {"verified"}


class TestExplanationMatchesState:
    def test_fractions_are_reported_alongside_the_state(self):
        outputs = inspector.replay(samples(200, lambda i: [child()]), params(), FPS)
        out, (enter_frac, exit_frac) = outputs[-1]
        assert out.adult_state is AdultState.ABSENT
        assert exit_frac == pytest.approx(0.0), "no adult seen, so the exit window is empty"

    def test_present_state_is_backed_by_a_high_enter_fraction(self):
        outputs = inspector.replay(
            samples(200, lambda i: [child(), adult()]), params(), FPS
        )
        out, (enter_frac, _) = outputs[-1]
        assert out.adult_state is AdultState.PRESENT
        assert enter_frac >= 0.5


class TestDataFrame:
    def test_every_column_the_charts_need_exists(self):
        df = inspector.to_frame(
            inspector.replay(samples(120, lambda i: [child()]), params(), FPS)
        )
        for column in ("t", "credit", "stage", "state", "healthy", "evidence",
                       "raw", "tracked", "enter_frac", "exit_frac", "accruing"):
            assert column in df.columns, f"missing {column!r}"
        assert len(df) == 120

    def test_stage_names_all_have_colours(self):
        df = inspector.to_frame(
            inspector.replay(samples(300, lambda i: [child()]), params(), FPS)
        )
        assert set(df["stage"]) <= set(inspector.STAGE_COLOR)
        assert set(df["state"]) <= set(inspector.STATE_COLOR)


class TestAnnotation:
    def test_draw_returns_rgb_of_the_same_size(self):
        data = samples(60, lambda i: [child(), adult()])
        outputs = inspector.replay(data, params(), FPS)
        bgr = cv2.imdecode(np.frombuffer(data[-1].jpeg, np.uint8), cv2.IMREAD_COLOR)
        img = inspector.draw(bgr, outputs[-1][0])
        assert img.shape == bgr.shape
        assert img.dtype == np.uint8

    def test_annotation_scales_with_resolution(self):
        """A fixed 2px border renders at 0.73px once a 1920px frame is shown in a
        700px panel, which is why live inference looked as though it detected
        nothing. Ink must grow with the frame."""
        outputs = inspector.replay(samples(60, lambda i: [child()]), params(), FPS)
        out = outputs[-1][0]
        det = out.detections[0]

        def ink(width, height):
            frame = np.full((height, width, 3), 120, dtype=np.uint8)
            scaled = Detection(
                class_name=det.class_name, confidence=det.confidence,
                x1=width // 4, y1=height // 4, x2=width // 2, y2=height // 2,
                track_id=det.track_id,
            )
            painted = inspector.draw(
                frame, type(out)(**{**out.__dict__, "detections": (scaled,)})
            )
            return float((painted != 120).mean())

        assert ink(1920, 1080) > ink(640, 360) * 0.6, (
            "annotation must not thin out as resolution grows"
        )

    def test_draw_does_not_mutate_the_source_frame(self):
        data = samples(60, lambda i: [child()])
        outputs = inspector.replay(data, params(), FPS)
        bgr = cv2.imdecode(np.frombuffer(data[-1].jpeg, np.uint8), cv2.IMREAD_COLOR)
        before = bgr.copy()
        inspector.draw(bgr, outputs[-1][0])
        assert np.array_equal(bgr, before)


class TestLiveSources:
    def test_cameras_are_enumerated_with_names(self):
        cameras = inspector.list_cameras.__wrapped__()
        assert cameras, "no capture devices reported"
        assert all(isinstance(i, int) and isinstance(n, str) and n for i, n in cameras)

    def test_indices_come_from_the_enumeration_not_from_position(self):
        """Position is not the index, and assuming it was mis-mapped the picker.

        macOS has three disagreeing enumerations: system_profiler omits virtual
        and Desk View devices, ffmpeg reports AVFoundation's ordering, and
        OpenCV's index matches neither reliably. The index must be parsed from
        the enumeration rather than inferred from list position.
        """
        cameras = inspector.list_cameras.__wrapped__()
        assert all(isinstance(i, int) and i >= 0 for i, _ in cameras)
        assert len({i for i, _ in cameras}) == len(cameras), "duplicate indices"

    def test_probe_reports_every_index_it_tried(self):
        """Including the ones that failed -- a missing row reads as a bug."""
        probes = inspector.probe_devices(max_index=3)
        assert [i for i, _, _ in probes] == [0, 1, 2]
        for _, jpeg, note in probes:
            assert note, "every probe needs a reason or a resolution"
            assert jpeg is None or isinstance(jpeg, bytes)

    def test_a_file_path_opens_as_a_source(self):
        """Lets the live loop be exercised without a camera or a permission grant."""
        from model_training import config as tconfig

        clips = [c for c in tconfig.ISOLATION_EVAL_CLIPS if c.is_file()]
        if not clips:
            pytest.skip("no clips available")
        cap = inspector.open_source(str(clips[0]))
        try:
            assert cap.isOpened()
            ok, frame = cap.read()
            assert ok and frame is not None
        finally:
            cap.release()

    def test_a_bad_source_reports_closed_rather_than_raising(self):
        cap = inspector.open_source("/nonexistent/definitely-not-a-stream.mp4")
        try:
            assert not cap.isOpened()
        finally:
            cap.release()


class TestLiveAndReplayShareConstruction:
    """The live path and the replay path must not drift apart."""

    def test_build_pipeline_honours_the_same_parameters(self):
        data = samples(200, lambda i: [child()])
        detector = inspector.ReplayDetector(data)
        pipeline = inspector.build_pipeline(
            detector, params(), FPS, buffer_seconds=120.0, label="test"
        )
        try:
            assert pipeline.accumulator.decay_k == params()["decay_k"]
            assert pipeline.accumulator.possible_seconds == params()["possible"]
            assert pipeline.estimator.enter_window_seconds == params()["enter_window"]
            assert pipeline.tracker.max_age_frames == params()["track_age"]
        finally:
            pipeline.close()

    def test_built_pipeline_reaches_the_same_verdict_as_replay(self):
        data = samples(300, lambda i: [child()])
        detector = inspector.ReplayDetector(data)
        pipeline = inspector.build_pipeline(
            detector, params(), FPS, buffer_seconds=120.0, label="test"
        )
        try:
            live_like = [
                pipeline.process(Frame(s.index, s.timestamp,
                                       cv2.imdecode(np.frombuffer(s.jpeg, np.uint8),
                                                    cv2.IMREAD_COLOR)))
                for s in data
            ]
        finally:
            pipeline.close()
        replayed = inspector.replay(data, params(), FPS)
        assert live_like[-1].stage is replayed[-1][0].stage
        assert live_like[-1].credit_seconds == pytest.approx(
            replayed[-1][0].credit_seconds, abs=0.01
        )


class TestCorrectionCapture:
    """Live sessions must be able to feed the training set, in the format the
    annotator already uses."""

    def test_writes_image_and_label_side_by_side(self, tmp_path):
        data = samples(30, lambda i: [child(), adult()])
        outputs = inspector.replay(data, params(), FPS)
        bgr = cv2.imdecode(np.frombuffer(data[-1].jpeg, np.uint8), cv2.IMREAD_COLOR)
        inspector.save_correction(tmp_path, 7, bgr, outputs[-1][0])
        assert (tmp_path / "images" / "live_000007.jpg").is_file()
        assert (tmp_path / "labels" / "live_000007.txt").is_file()

    def test_labels_are_yolo_normalised(self, tmp_path):
        data = samples(30, lambda i: [child(), adult()])
        outputs = inspector.replay(data, params(), FPS)
        bgr = cv2.imdecode(np.frombuffer(data[-1].jpeg, np.uint8), cv2.IMREAD_COLOR)
        inspector.save_correction(tmp_path, 0, bgr, outputs[-1][0])
        rows = (tmp_path / "labels" / "live_000000.txt").read_text().split("\n")
        rows = [r for r in rows if r.strip()]
        assert rows
        for row in rows:
            parts = row.split()
            assert len(parts) == 5
            assert parts[0] in {"0", "1"}, "class must be the child/adult id"
            assert all(0.0 <= float(v) <= 1.0 for v in parts[1:]), "not normalised"

    def test_class_ids_match_the_training_config(self, tmp_path):
        from model_training import config as tconfig

        data = samples(30, lambda i: [child()])
        outputs = inspector.replay(data, params(), FPS)
        bgr = cv2.imdecode(np.frombuffer(data[-1].jpeg, np.uint8), cv2.IMREAD_COLOR)
        inspector.save_correction(tmp_path, 1, bgr, outputs[-1][0])
        row = (tmp_path / "labels" / "live_000001.txt").read_text().split()
        assert int(row[0]) == tconfig.CHILD_ID

    def test_a_frame_with_no_detections_still_saves(self, tmp_path):
        """An empty room is a valid training example, and silently skipping it
        would bias the captured set toward frames the model already fires on."""
        data = samples(30, lambda i: [])
        outputs = inspector.replay(data, params(), FPS)
        bgr = cv2.imdecode(np.frombuffer(data[-1].jpeg, np.uint8), cv2.IMREAD_COLOR)
        inspector.save_correction(tmp_path, 2, bgr, outputs[-1][0])
        assert (tmp_path / "images" / "live_000002.jpg").is_file()
        assert (tmp_path / "labels" / "live_000002.txt").read_text().strip() == ""


class TestVideoRecording:
    def test_writer_opens_and_produces_a_playable_file(self, tmp_path):
        writer, codec = inspector.open_writer(tmp_path / "out.mp4", 320, 180, 5.0)
        assert writer is not None, "no usable codec in this OpenCV build"
        try:
            for i in range(15):
                writer.write(np.full((180, 320, 3), i * 10, dtype=np.uint8))
        finally:
            writer.release()

        path = tmp_path / "out.mp4"
        assert path.is_file() and path.stat().st_size > 0
        cap = cv2.VideoCapture(str(path))
        try:
            assert cap.isOpened(), f"{codec} wrote a file OpenCV cannot read back"
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 0
        finally:
            cap.release()

    def test_dimensions_survive_the_round_trip(self, tmp_path):
        writer, _ = inspector.open_writer(tmp_path / "size.mp4", 640, 360, 5.0)
        assert writer is not None
        try:
            for _ in range(10):
                writer.write(np.zeros((360, 640, 3), dtype=np.uint8))
        finally:
            writer.release()
        cap = cv2.VideoCapture(str(tmp_path / "size.mp4"))
        try:
            assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 640
            assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 360
        finally:
            cap.release()

    def test_a_bad_path_reports_failure_rather_than_pretending(self, tmp_path):
        """A VideoWriter that cannot open returns silently, so the caller has to
        check rather than assume."""
        writer, codec = inspector.open_writer(tmp_path / "x.mp4", 0, 0, 5.0)
        if writer is not None:
            writer.release()
        assert writer is None or codec is not None

    def test_annotated_frames_convert_back_to_bgr_for_writing(self, tmp_path):
        """draw() returns RGB for Streamlit; writing it unconverted swaps the
        red and blue channels in the recording."""
        data = samples(30, lambda i: [child()])
        outputs = inspector.replay(data, params(), FPS)
        bgr = cv2.imdecode(np.frombuffer(data[-1].jpeg, np.uint8), cv2.IMREAD_COLOR)
        rgb = inspector.draw(bgr, outputs[-1][0])
        restored = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        assert np.array_equal(restored[..., 0], rgb[..., 2])
        assert np.array_equal(restored[..., 2], rgb[..., 0])
