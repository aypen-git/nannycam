"""Baby-alone (isolation) detection — the Stage-1 anchor feature.

.. deprecated:: Superseded by ``nannycam.isolation``. One adult-looking frame resets
   this timer. Nothing in the product uses it; it stays for older scripts and tests.

'Baby alone' = a baby is present in frame with no adult, continuously, for
longer than a configurable duration. The logic is deliberately source-agnostic:
it consumes frames from :class:`~nannycam.capture.FrameGrabber`, which reads an
uploaded file (dev) or a live RTSP / webcam feed (prod) with no code change.

Two entry points share one core (:class:`BabyAloneDetector`):

* :func:`run_presence` + :func:`evaluate_isolation` — a batch, two-phase path for
  the dev workbench. The expensive detection pass is computed once and cached;
  the cheap isolation replay re-runs instantly when duration thresholds change.
* :func:`stream_baby_alone` — a live generator for a real-time feed that yields a
  status per frame and fires the notifier the moment a threshold is crossed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

from nannycam.capture import FrameGrabber
from nannycam.notify import BabyAloneAlert, BabyAloneNotifier, format_baby_alone_message
from nannycam.presence import IsolationMonitor
from nannycam.presence.isolation_monitor import IsolationEventKind
from nannycam.types import Detection, Frame, PresenceFrame

# COCO-pretrained fallback labels an adult-sized person "adult"; a real feed may
# also carry a raw "person" label before the Stage-2.1 baby/adult fine-tune.
_ADULT_CLASSES = ("adult", "person")


def derive_presence(
    detections: list[Detection], adult_classes: tuple[str, ...] = _ADULT_CLASSES
) -> tuple[bool, bool]:
    """Collapse a frame's detections into ``(baby_present, adult_present)`` booleans."""
    baby_present = any(d.class_name == "child" for d in detections)
    adult_present = any(d.class_name in adult_classes for d in detections)
    return baby_present, adult_present


@dataclass
class PresenceTrace:
    """Per-frame detector output, independent of any duration threshold.

    Produced by the expensive detection pass (:func:`run_presence`) and cached so
    the cheap isolation replay can re-run under new thresholds without touching
    the model again.
    """

    frame_index: int
    timestamp: float
    detections: list[Detection]
    baby_present: bool
    adult_present: bool


@dataclass
class BabyAloneStatus:
    """Per-frame isolation state derived from a :class:`PresenceTrace`."""

    frame_index: int
    timestamp: float
    detections: list[Detection]
    baby_present: bool
    adult_present: bool
    alone: bool  # baby present, no adult
    isolation_elapsed_seconds: float
    tier: int  # 0 = ok, 1 = past tier-1 duration, 2 = past tier-2 duration
    alerts: list[BabyAloneAlert] = field(default_factory=list)


class BabyAloneDetector:
    """Stateful per-frame baby-alone tracker shared by the batch and live paths.

    Wraps :class:`~nannycam.presence.IsolationMonitor` for authoritative,
    fire-once-per-episode threshold crossings, and tracks elapsed alone-time for
    live display. Fires ``notifier`` on each crossing.

    Args:
        tier1_seconds: Alert when the baby has been alone this long.
        tier2_seconds: Escalate when the baby has been alone this long (> tier1).
        notifier: Optional :class:`~nannycam.notify.BabyAloneNotifier` to fire on crossings.
        source_label: Feed identifier attached to alerts (filename or camera URL).
        adult_classes: Detection class names counted as "an adult is present".
    """

    def __init__(
        self,
        tier1_seconds: float,
        tier2_seconds: float,
        notifier: BabyAloneNotifier | None = None,
        source_label: str = "camera",
        adult_classes: tuple[str, ...] = _ADULT_CLASSES,
    ) -> None:
        if tier2_seconds <= tier1_seconds:
            raise ValueError("tier2_seconds must be greater than tier1_seconds")
        self.tier1_seconds = tier1_seconds
        self.tier2_seconds = tier2_seconds
        self.notifier = notifier
        self.source_label = source_label
        self.adult_classes = adult_classes

        self._monitor = IsolationMonitor(
            tier1_minutes=tier1_seconds / 60.0, tier2_minutes=tier2_seconds / 60.0
        )
        self._alone = False
        self._alone_start: float | None = None

    def update(self, trace: PresenceTrace) -> BabyAloneStatus:
        """Feed one frame's presence booleans and return its baby-alone status."""
        alone = trace.baby_present and not trace.adult_present

        if alone:
            if not self._alone:
                self._alone = True
                self._alone_start = trace.timestamp
            assert self._alone_start is not None
            elapsed = trace.timestamp - self._alone_start
        else:
            self._alone = False
            self._alone_start = None
            elapsed = 0.0

        events = self._monitor.update(
            PresenceFrame(
                timestamp=trace.timestamp,
                baby_present=trace.baby_present,
                adult_present=trace.adult_present,
            )
        )

        alerts: list[BabyAloneAlert] = []
        for ev in events:
            tier = 1 if ev.kind == IsolationEventKind.TIER1 else 2
            alert = BabyAloneAlert(
                timestamp=ev.timestamp,
                tier=tier,
                duration_seconds=ev.duration_seconds,
                message=format_baby_alone_message(ev.duration_seconds, tier),
                source_label=self.source_label,
            )
            alerts.append(alert)
            if self.notifier is not None:
                self.notifier.notify(alert)

        current_tier = 0
        if alone:
            if elapsed >= self.tier2_seconds:
                current_tier = 2
            elif elapsed >= self.tier1_seconds:
                current_tier = 1

        return BabyAloneStatus(
            frame_index=trace.frame_index,
            timestamp=trace.timestamp,
            detections=trace.detections,
            baby_present=trace.baby_present,
            adult_present=trace.adult_present,
            alone=alone,
            isolation_elapsed_seconds=round(elapsed, 2),
            tier=current_tier,
            alerts=alerts,
        )


def run_presence(
    source: str,
    detector,
    fps: float | None = None,
    max_frames: int | None = None,
    skip: int = 1,
    adult_classes: tuple[str, ...] = _ADULT_CLASSES,
    on_progress=None,
) -> list[PresenceTrace]:
    """Run the detector over every frame of ``source`` (the expensive pass).

    Detection runs every ``skip``-th frame; intermediate frames carry the last
    boxes forward so every frame index still gets a trace — enough for a
    frame-accurate scrubber over a clip sampled at reduced density for speed.

    Args:
        source: File path, RTSP URL, or webcam index string.
        detector: Object with ``detect(frame) -> list[Detection]``.
        fps: Frames-per-second used for timestamps.
        max_frames: Stop after this many frames (``None`` = whole clip).
        skip: Run detection every Nth frame; reuse the last result in between.
        adult_classes: Class names that count as an adult being present.
        on_progress: Optional callback(frame_index) for UI progress.

    Returns:
        One :class:`PresenceTrace` per frame, in order.
    """
    grabber = FrameGrabber(source, fps=fps)
    traces: list[PresenceTrace] = []
    last_detections: list[Detection] = []

    try:
        for frame in grabber:
            if max_frames is not None and frame.index >= max_frames:
                break
            if frame.index % max(1, skip) == 0:
                last_detections = detector.detect(frame)
            baby_present, adult_present = derive_presence(last_detections, adult_classes)
            traces.append(
                PresenceTrace(
                    frame_index=frame.index,
                    timestamp=frame.timestamp,
                    detections=last_detections,
                    baby_present=baby_present,
                    adult_present=adult_present,
                )
            )
            if on_progress is not None:
                on_progress(frame.index)
    finally:
        grabber.close()

    return traces


def evaluate_isolation(
    traces: list[PresenceTrace],
    tier1_seconds: float,
    tier2_seconds: float,
    notifier: BabyAloneNotifier | None = None,
    source_label: str = "clip",
) -> list[BabyAloneStatus]:
    """Replay cached presence traces through the isolation logic (the cheap pass).

    Pure state-machine replay, so it is safe to re-run on every threshold change
    without re-detecting. Returns one :class:`BabyAloneStatus` per input trace.
    """
    detector = BabyAloneDetector(
        tier1_seconds=tier1_seconds,
        tier2_seconds=tier2_seconds,
        notifier=notifier,
        source_label=source_label,
    )
    return [detector.update(t) for t in traces]


def stream_baby_alone(
    source: str,
    detector,
    tier1_seconds: float,
    tier2_seconds: float,
    notifier: BabyAloneNotifier | None = None,
    fps: float | None = None,
    skip: int = 1,
    source_label: str | None = None,
    adult_classes: tuple[str, ...] = _ADULT_CLASSES,
) -> Iterator[BabyAloneStatus]:
    """Yield live baby-alone status per frame from a real-time (or file) source.

    Detection + isolation run in one pass and the notifier fires the instant a
    duration threshold is crossed — the production path. Consume this generator
    from a live loop; it ends when the stream closes (or never, for a live feed
    until the consumer stops iterating).

    Args:
        source: RTSP URL, webcam index string, or a file path (dev smoke test).
        detector: Object with ``detect(frame) -> list[Detection]``.
        tier1_seconds: Alert after the baby is alone this long.
        tier2_seconds: Escalate after the baby is alone this long.
        notifier: Notifier fired on each threshold crossing.
        fps: Frames-per-second used for timestamps.
        skip: Run detection every Nth frame; reuse the last result in between.
        source_label: Feed label for alerts (defaults to ``source``).
        adult_classes: Class names that count as an adult being present.

    Yields:
        A :class:`BabyAloneStatus` for each frame read.
    """
    tracker = BabyAloneDetector(
        tier1_seconds=tier1_seconds,
        tier2_seconds=tier2_seconds,
        notifier=notifier,
        source_label=source_label or source,
        adult_classes=adult_classes,
    )
    grabber = FrameGrabber(source, fps=fps)
    last_detections: list[Detection] = []

    try:
        for frame in grabber:
            if frame.index % max(1, skip) == 0:
                last_detections = detector.detect(frame)
            baby_present, adult_present = derive_presence(last_detections, adult_classes)
            yield tracker.update(
                PresenceTrace(
                    frame_index=frame.index,
                    timestamp=frame.timestamp,
                    detections=last_detections,
                    baby_present=baby_present,
                    adult_present=adult_present,
                )
            )
    finally:
        grabber.close()
