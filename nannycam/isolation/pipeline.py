"""The v1 flowchart, in code.

Eight components, each built and tested alone; this is where they have to agree
with each other. Per frame::

    frame -> detector -----------------> raw detections
                |                              |
                |                              +-> scene health -> UNKNOWN gate
                |                              |                        |
                +-> tracker -> stabilised -----+                   camera health
                                   |
                                   +-> adult evidence -> accumulator -> ladder
                                                                          |
                                                             verifier <---+
                                                                          |
                                                                    notification

Two ordering decisions carry real weight.

**Scene health reads raw detections; everything else reads tracked ones.** The
assessor is judging the *detector's* observational quality, so it must see what
the detector actually said - not what the tracker concluded after smoothing it.
Feeding it tracked output would let the tracker's stabilisation hide exactly the
degradation the assessor exists to notice.

**Verification runs off the frame loop.** Re-reading a 60-second window at 5 fps
is 300 inferences; doing that inline would stall the live path for a minute. It
is submitted to a worker instead, and the ladder already treats a verdict that
has not arrived by ``CONFIRMED`` as ``INCONCLUSIVE`` - so lateness degrades to a
notification marked unverified rather than to a stall or to silence. That
tolerance was designed in before there was anything to be late.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Iterator

from nannycam.capture.ring_buffer import FrameRingBuffer
from nannycam.isolation.accumulator import IsolationAccumulator, IsolationStage, IsolationStatus
from nannycam.isolation.evidence import (
    AdultState,
    AdultStateEstimator,
    ChildPresenceEstimator,
    EvidenceSample,
)
from nannycam.isolation.health import CameraHealthAlert, CameraHealthMonitor
from nannycam.isolation.ladder import EscalationLadder, IsolationAlert, VerificationOutcome
from nannycam.isolation.scene import SceneHealthAssessor, measure
from nannycam.isolation.verifier import RetrospectiveVerifier, VerificationResult
from nannycam.tracker import Tracker
from nannycam.types import Detection, Frame


@dataclass(frozen=True)
class PipelineOutput:
    """Everything one frame produced, including what did not fire.

    Deliberately verbose: an alert has to be explainable months later, and the
    only way that holds is if the trace behind it was recorded at the time
    rather than reconstructed afterwards.
    """

    timestamp: float
    frame_index: int
    detections: tuple[Detection, ...] = ()
    raw_detection_count: int = 0
    adult_evidence: float = 0.0
    accruing: bool = False
    frozen: bool = False
    verification_pending: bool = False
    scene_healthy: bool = True
    scene_reasons: tuple[str, ...] = ()
    windowed_confidence: float | None = None
    adult_state: AdultState = AdultState.UNKNOWN
    child_present: bool = False
    credit_seconds: float = 0.0
    stage: IsolationStage = IsolationStage.IDLE
    alerts: tuple[IsolationAlert, ...] = ()
    health_alerts: tuple[CameraHealthAlert, ...] = ()
    verification: VerificationResult | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)


class IsolationPipeline:
    """One camera's worth of the v1 decision path.

    Args:
        detector: Object with ``detect(frame) -> list[Detection]``.
        verifier: Retrospective verifier. ``None`` disables verification, and
            every candidate then notifies marked unverified - which is the
            correct degradation, not a silent one.
        fps: Sampling rate, used for buffer sizing.
        buffer_seconds: Rolling window retained for verification and the parent
            clip.
        source_label: Feed identifier attached to every alert.
        async_verification: Run verification on a worker thread. False runs it
            inline, which is what tests want and production does not.
    """

    def __init__(
        self,
        detector,
        verifier: RetrospectiveVerifier | None = None,
        fps: float = 5.0,
        buffer_seconds: float = 600.0,
        source_label: str = "camera",
        async_verification: bool = True,
        jpeg_quality: int | None = 85,
        estimator: AdultStateEstimator | None = None,
        accumulator: IsolationAccumulator | None = None,
        scene_assessor: SceneHealthAssessor | None = None,
        tracker: Tracker | None = None,
        health_monitor: CameraHealthMonitor | None = None,
        ladder: EscalationLadder | None = None,
        child_presence: ChildPresenceEstimator | None = None,
    ) -> None:
        self.detector = detector
        self.verifier = verifier
        self.fps = fps
        self.source_label = source_label

        self.buffer = FrameRingBuffer(
            seconds=buffer_seconds, fps=fps, jpeg_quality=jpeg_quality
        )
        self.scene = scene_assessor or SceneHealthAssessor()
        self.tracker = tracker or Tracker()
        self.estimator = estimator or AdultStateEstimator()
        self.child_presence = child_presence or ChildPresenceEstimator()
        self.accumulator = accumulator or IsolationAccumulator()
        # The demotion target belongs to the accumulator's scale, not the
        # ladder's. Left to independent defaults the two silently disagree: a
        # demotion above the CONFIRMED threshold pushes an *overturned* episode
        # straight back over the line and fires the alert the overturn existed
        # to suppress. Derive it, and reject a supplied ladder that cannot work.
        self.ladder = ladder or EscalationLadder(
            demote_to_seconds=self.accumulator.possible_seconds,
            source_label=source_label,
        )
        if self.ladder.demote_to_seconds >= self.accumulator.probable_seconds:
            raise ValueError(
                f"ladder demote_to_seconds ({self.ladder.demote_to_seconds}) must be "
                f"below the accumulator's probable threshold "
                f"({self.accumulator.probable_seconds}), or an overturned episode "
                "re-escalates immediately and notifies anyway"
            )
        self.health = health_monitor or CameraHealthMonitor(source_label=source_label)

        self._executor = ThreadPoolExecutor(max_workers=1) if async_verification else None
        self._pending: Future | None = None
        self._unreadable_verdict = False
        # The span the credit accrued over, which is what verification re-reads.
        self._episode_start: float | None = None

    # -- main loop ---------------------------------------------------------

    def process(self, frame: Frame) -> PipelineOutput:
        """Run one frame through the whole path."""
        self.buffer.append(frame)
        notes: list[str] = []

        raw = list(self.detector.detect(frame))

        # Raw, not tracked: the assessor is judging the detector, so it must see
        # what the detector said before the tracker smoothed it.
        verdict = self.scene.assess(measure(frame.bgr, raw))
        health_alerts = tuple(
            self.health.update(frame.timestamp, verdict.healthy, verdict.reasons)
        )

        tracked = self.tracker.update(raw)
        adults = [d.confidence for d in tracked if d.class_name == "adult"]
        child_present = self.child_presence.update(
            frame.timestamp,
            any(d.class_name == "child" for d in tracked),
            verdict.healthy,
        )

        adult_state = self.estimator.update(
            EvidenceSample(
                timestamp=frame.timestamp,
                adult_evidence=max(adults, default=0.0),
                child_present=child_present,
                scene_healthy=verdict.healthy,
            )
        )

        status = self.accumulator.update(frame.timestamp, adult_state, child_present)
        if status.discontinuity:
            notes.append("stream discontinuity; credit frozen")
        self._track_episode(status)

        self._unreadable_verdict = False
        verification = self._collect_verdict(notes)
        outcome = self.ladder.observe(status)
        notes.extend(outcome.notes)

        if outcome.request_verification:
            self._request_verification(frame.timestamp, notes)

        if outcome.credit_override is not None:
            self.accumulator.set_credit(outcome.credit_override)
        if self._unreadable_verdict:
            health_alerts += (
                self.health.report_unreadable(frame.timestamp, "verifier: window unreadable"),
            )
        if outcome.near_miss:
            notes.append("near miss retained for training")

        return PipelineOutput(
            timestamp=frame.timestamp,
            frame_index=frame.index,
            detections=tuple(tracked),
            raw_detection_count=len(raw),
            adult_evidence=max(adults, default=0.0),
            accruing=status.accruing,
            frozen=status.frozen,
            verification_pending=self._pending is not None,
            scene_healthy=verdict.healthy,
            scene_reasons=verdict.reasons,
            windowed_confidence=verdict.windowed_confidence,
            adult_state=adult_state,
            child_present=child_present,
            credit_seconds=self.accumulator.credit_seconds,
            stage=self.accumulator.stage,
            alerts=outcome.alerts,
            health_alerts=health_alerts,
            verification=verification,
            notes=tuple(notes),
        )

    def run(self, frames) -> Iterator[PipelineOutput]:
        """Process an iterable of frames, yielding one output each."""
        for frame in frames:
            yield self.process(frame)

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def __enter__(self) -> IsolationPipeline:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # -- verification ------------------------------------------------------

    def _track_episode(self, status: IsolationStatus) -> None:
        if status.credit_seconds <= 0.0:
            self._episode_start = None
        elif self._episode_start is None:
            self._episode_start = status.timestamp

    def _request_verification(self, now: float, notes: list[str]) -> None:
        if self.verifier is None:
            notes.append("no verifier configured; candidate will notify unverified")
            return
        if self._pending is not None:
            notes.append("verification already in flight")
            return

        start = self._episode_start if self._episode_start is not None else now
        if self._executor is None:
            result = self.verifier.verify(self.buffer, start, now)
            self._apply_verdict(result.outcome, notes)
            return
        self._pending = self._executor.submit(self.verifier.verify, self.buffer, start, now)
        notes.append(f"verification submitted for {start:.1f}-{now:.1f}s")

    def _apply_verdict(self, outcome: VerificationOutcome, notes: list[str]) -> None:
        """Hand a verdict to the ladder and enact whatever it decides.

        Shared by the inline and threaded paths on purpose. They diverged once -
        the inline path recorded the verdict and discarded the ladder's response,
        so an OVERTURN never demoted anything and the suppressed alert fired
        anyway. Two call sites, one behaviour.
        """
        decision = self.ladder.record_verification(outcome)
        notes.extend(decision.notes)
        if decision.credit_override is not None:
            self.accumulator.set_credit(decision.credit_override)
        if decision.camera_health:
            self._unreadable_verdict = True
        if decision.near_miss:
            notes.append("near miss retained for training")

    def _collect_verdict(self, notes: list[str]) -> VerificationResult | None:
        """Take a finished verdict, if one is ready. Never waits.

        Waiting would stall the live path for the length of a re-read, and the
        ladder is already built to treat a late verdict as INCONCLUSIVE.
        """
        if self._pending is None or not self._pending.done():
            return None

        future, self._pending = self._pending, None
        try:
            result = future.result()
        except Exception as exc:  # noqa: BLE001 - a failed verifier must not fail the loop
            notes.append(f"verification failed ({exc.__class__.__name__}); treating as inconclusive")
            self._apply_verdict(VerificationOutcome.INCONCLUSIVE, notes)
            return None

        self._apply_verdict(result.outcome, notes)
        return result
