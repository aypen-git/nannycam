"""Core pipeline wiring — shared by scripts and tests."""

from __future__ import annotations

from dataclasses import dataclass

from nannycam.capture import FrameGrabber
from nannycam.impact import ImpactDiagnostics, merge_adult_baby_pose
from nannycam.presence import IsolationMonitor
from nannycam.presence.isolation_monitor import IsolationEvent
from nannycam.types import Detection, PipelineEvent, PoseResult, PresenceFrame


def run_isolation_pipeline(
    source: str,
    detector,
    tier1_seconds: float,
    tier2_seconds: float,
    max_frames: int | None = None,
    fps: float | None = None,
    on_frame=None,
) -> list[IsolationEvent]:
    """Process a video source and return all isolation events detected.

    Args:
        source: Local video path or RTSP URL.
        detector: Any object with a ``detect(frame) -> list[Detection]`` method.
        tier1_seconds: Seconds baby alone before Tier 1 event.
        tier2_seconds: Seconds baby alone before Tier 2 event.
        max_frames: Stop after this many frames (``None`` = whole video).
        fps: Frames-per-second used for timestamp calculation in FrameGrabber.
        on_frame: Optional callback(frame, detections, events) called each frame.

    Returns:
        Flat list of all :class:`~nannycam.presence.isolation_monitor.IsolationEvent`
        instances fired during the run, in chronological order.
    """
    monitor = IsolationMonitor(
        tier1_minutes=tier1_seconds / 60.0,
        tier2_minutes=tier2_seconds / 60.0,
    )

    events: list[IsolationEvent] = []
    grabber = FrameGrabber(source, fps=fps)

    try:
        for frame in grabber:
            if max_frames is not None and frame.index >= max_frames:
                break

            detections = detector.detect(frame)
            baby_present = any(d.class_name == "child" for d in detections)
            adult_present = any(d.class_name in ("adult", "person") for d in detections)

            pf = PresenceFrame(
                timestamp=frame.timestamp,
                baby_present=baby_present,
                adult_present=adult_present,
            )
            new_events = monitor.update(pf)
            events.extend(new_events)

            if on_frame is not None:
                on_frame(frame, detections, new_events)
    finally:
        grabber.close()

    return events


@dataclass
class PerceptionFrame:
    """Per-frame detection + tracking + pose output — independent of any reasoning thresholds.

    Expensive to produce (runs the detector, tracker, and pose model), so callers
    that need to re-run reasoning under different thresholds should compute a list
    of these once with :func:`run_perception` and replay it through
    :func:`apply_reasoning` as many times as needed.
    """

    frame_index: int
    timestamp: float
    detections: list[Detection]
    poses: list[PoseResult]
    baby_present: bool
    adult_present: bool


def run_perception(
    source: str,
    detector,
    pose_estimator,
    tracker,
    fps: float | None = None,
    max_frames: int | None = None,
    skip: int = 1,
    on_frame=None,
) -> list[PerceptionFrame]:
    """Run detection + tracking + pose estimation over every frame of ``source``.

    Detection/pose/tracking inference runs every ``skip``-th frame; frames in
    between carry forward the last computed boxes/poses so every frame index
    still gets an entry — this lets a UI drive a frame-accurate scrubber over
    a video that was only sampled at reduced density for speed.

    Args:
        source: Local video path or RTSP URL.
        detector: Object with ``detect(frame) -> list[Detection]``.
        pose_estimator: Object with ``estimate(frame, detections) -> list[PoseResult]``.
        tracker: Object with ``update(detections) -> list[Detection]`` (assigns ``track_id``).
        fps: Frames-per-second used for timestamp calculation.
        max_frames: Stop after this many frames (``None`` = whole video).
        skip: Run detection/tracking/pose every Nth frame; other frames reuse the last result.
        on_frame: Optional callback(frame, detections, poses) called each frame.

    Returns:
        One :class:`PerceptionFrame` per video frame, in order.
    """
    grabber = FrameGrabber(source, fps=fps)
    results: list[PerceptionFrame] = []
    last_detections: list[Detection] = []
    last_poses: list[PoseResult] = []

    try:
        for frame in grabber:
            if max_frames is not None and frame.index >= max_frames:
                break

            if frame.index % max(1, skip) == 0:
                last_detections = tracker.update(detector.detect(frame))
                last_poses = pose_estimator.estimate(frame, last_detections)

            baby_present = any(d.class_name == "child" for d in last_detections)
            adult_present = any(d.class_name == "adult" for d in last_detections)

            results.append(
                PerceptionFrame(
                    frame_index=frame.index,
                    timestamp=frame.timestamp,
                    detections=last_detections,
                    poses=last_poses,
                    baby_present=baby_present,
                    adult_present=adult_present,
                )
            )
            if on_frame is not None:
                on_frame(frame, last_detections, last_poses)
    finally:
        grabber.close()

    return results


@dataclass
class FrameTrace:
    """Per-frame isolation + impact reasoning derived from a :class:`PerceptionFrame` stream."""

    frame_index: int
    timestamp: float
    baby_present: bool
    adult_present: bool
    isolation_elapsed_seconds: float
    current_tier: int
    diagnostics: ImpactDiagnostics
    new_events: list[PipelineEvent]


def apply_reasoning(
    perception: list[PerceptionFrame],
    isolation_monitor: IsolationMonitor,
    impact_gate,
    scorer,
    pose_history_frames: int = 30,
) -> list[FrameTrace]:
    """Replay cached perception output through the isolation/impact/scoring logic.

    Pure Python state-machine replay over already-computed detections/poses, so
    it's cheap enough to re-run on every threshold-slider change without
    re-running detection or pose estimation.

    Args:
        perception: Output of :func:`run_perception`.
        isolation_monitor: Fresh :class:`~nannycam.presence.IsolationMonitor`.
        impact_gate: Fresh :class:`~nannycam.impact.ImpactGate`.
        scorer: Fresh :class:`~nannycam.scorer.EventScorer`.
        pose_history_frames: Rolling window length for the impact gate's merged pose history.

    Returns:
        One :class:`FrameTrace` per input :class:`PerceptionFrame`.
    """
    traces: list[FrameTrace] = []
    combined_history: list[PoseResult] = []
    isolating = False
    isolation_start: float | None = None
    current_tier = 0

    for pf in perception:
        if not pf.baby_present or pf.adult_present:
            isolating = False
            isolation_start = None
            elapsed = 0.0
        else:
            if not isolating:
                isolating = True
                isolation_start = pf.timestamp
            assert isolation_start is not None
            elapsed = pf.timestamp - isolation_start

        presence = PresenceFrame(
            timestamp=pf.timestamp, baby_present=pf.baby_present, adult_present=pf.adult_present
        )
        iso_events = isolation_monitor.update(presence)

        adult_det = next((d for d in pf.detections if d.class_name == "adult"), None)
        baby_det = next((d for d in pf.detections if d.class_name == "child"), None)
        adult_pose = next((p for p in pf.poses if adult_det and p.track_id == adult_det.track_id), None)
        baby_pose = next((p for p in pf.poses if baby_det and p.track_id == baby_det.track_id), None)

        merged = merge_adult_baby_pose(adult_pose, baby_pose)
        if merged is not None:
            combined_history.append(merged)
            if len(combined_history) > pose_history_frames:
                combined_history.pop(0)

        diagnostics = impact_gate.diagnostics(combined_history)

        new_events: list[PipelineEvent] = []
        for iso_ev in iso_events:
            new_events.extend(scorer.ingest_isolation(iso_ev))
        new_events.extend(scorer.ingest_impact(diagnostics.result, pf.timestamp))

        if new_events:
            current_tier = max([current_tier] + [int(e.tier) for e in new_events])

        traces.append(
            FrameTrace(
                frame_index=pf.frame_index,
                timestamp=pf.timestamp,
                baby_present=pf.baby_present,
                adult_present=pf.adult_present,
                isolation_elapsed_seconds=round(elapsed, 2),
                current_tier=current_tier,
                diagnostics=diagnostics,
                new_events=new_events,
            )
        )

    return traces
