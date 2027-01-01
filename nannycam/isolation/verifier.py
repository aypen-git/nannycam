"""Re-read the buffered window before waking a parent.

Alert latency is already minutes, so seconds of compute are free. That budget
buys something the live path structurally cannot have: **hindsight**. The live
estimator sees each frame once, in order, and must decide with no knowledge of
what comes next. The verifier reads the same frames knowing how the episode
ended, and can therefore see the adult who reappears two seconds after the timer
expired.

It applies the *same* rigour, deliberately. The temptation is to write a second,
looser rule here - "any adult box overturns" - but that reintroduces exactly the
single-frame fragility the whole decision layer exists to remove, and it does so
on the transition that produces silence. So the verifier replays the window
through the very same :class:`~nannycam.isolation.evidence.AdultStateEstimator`,
and what it adds is passes, not leniency:

* **forwards**, as the live path saw it, and
* **backwards**, which the live path could never do.

An adult established in either direction is an adult who was there. Reading in
reverse is not a trick: presence is symmetric in time, and a person entering at
the end of a window is as much evidence against isolation as one leaving at the
start.

The four outcomes are distinct because conflating any pair causes a different
failure - see :mod:`nannycam.isolation.ladder`, which consumes them. The one
this module must get right is the difference between *"I cannot confirm"* and
*"the scene was unreadable"*: the first still notifies, marked unverified, and
the second clears the episode and routes to camera health.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from nannycam.isolation.evidence import AdultState, AdultStateEstimator, EvidenceSample
from nannycam.isolation.ladder import VerificationOutcome
from nannycam.isolation.scene import SceneHealthAssessor, measure
from nannycam.types import Frame

# A window this sparsely populated cannot support a confident verdict either
# way. Fewer frames than the live estimator needs to change its own mind is not
# evidence, it is a coincidence.
MIN_FRAMES = 15

# Fraction of the window that must be unreadable before the whole window is
# called degraded. A few bad frames in an otherwise fine minute is ordinary;
# most of it being unreadable means the credit rests on nothing.
DEGRADED_FRACTION = 0.5

# Re-reads share the CPU with the live path. Above this many frames the window is
# sampled evenly: the estimator judges fractions of a window, so an even sample
# carries the same evidence at a bounded cost.
MAX_FRAMES = 150


@dataclass(frozen=True)
class VerificationResult:
    """A verdict plus enough detail to explain it after the fact."""

    outcome: VerificationOutcome
    frames_examined: int = 0
    degraded_fraction: float = 0.0
    adult_found_forward: bool = False
    adult_found_backward: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def hindsight_only(self) -> bool:
        """True when only the reverse pass found the adult.

        The interesting case: something the live path could not have seen no
        matter how well it was tuned. These are the episodes worth keeping.
        """
        return self.adult_found_backward and not self.adult_found_forward


class RetrospectiveVerifier:
    """Second opinion on an isolation candidate, using the buffered past.

    Args:
        detector: Object with ``detect(frame) -> list[Detection]``. Given the
            time budget, this should run at the checkpoint's full resolution -
            the live path may be sampling more cheaply.
        estimator_factory: Builds a fresh
            :class:`~nannycam.isolation.evidence.AdultStateEstimator` per pass.
            Fresh matters: a reused estimator would carry the forward pass's
            belief into the backward one.
        scene_assessor: Judges readability. A fresh assessor is used per
            verification so a camera's long-run baseline cannot mask a window
            that was locally unreadable.
        min_frames: Below this the verdict is INCONCLUSIVE regardless.
        max_frames: Above this the window is sampled evenly.
    """

    def __init__(
        self,
        detector,
        estimator_factory=AdultStateEstimator,
        scene_assessor: SceneHealthAssessor | None = None,
        min_frames: int = MIN_FRAMES,
        degraded_fraction: float = DEGRADED_FRACTION,
        max_frames: int = MAX_FRAMES,
    ) -> None:
        self.detector = detector
        self.estimator_factory = estimator_factory
        self.scene_assessor = scene_assessor
        self.min_frames = min_frames
        self.degraded_fraction = degraded_fraction
        self.max_frames = max_frames

    def verify(self, buffer, start_s: float, end_s: float) -> VerificationResult:
        """Re-examine ``[start_s, end_s]`` and return a verdict.

        Args:
            buffer: A :class:`~nannycam.capture.ring_buffer.FrameRingBuffer`.
            start_s: Window start, in stream time.
            end_s: Window end, in stream time.
        """
        if not buffer.covers(start_s, end_s):
            # Half the evidence supports a hedge, not a conclusion. The ladder
            # turns this into a notification marked unverified rather than into
            # silence.
            return VerificationResult(
                outcome=VerificationOutcome.INCONCLUSIVE,
                notes=("buffer does not span the requested window",),
            )

        frames = buffer.window(start_s, end_s)
        if len(frames) < self.min_frames:
            return VerificationResult(
                outcome=VerificationOutcome.INCONCLUSIVE,
                frames_examined=len(frames),
                notes=(f"only {len(frames)} frames in window, need {self.min_frames}",),
            )

        if len(frames) > self.max_frames:
            step = len(frames) / self.max_frames
            frames = [frames[int(i * step)] for i in range(self.max_frames)]

        observations = [(f, self.detector.detect(f)) for f in frames]

        degraded = self._degraded_fraction(observations)
        if degraded > self.degraded_fraction:
            return VerificationResult(
                outcome=VerificationOutcome.SCENE_DEGRADED,
                frames_examined=len(frames),
                degraded_fraction=degraded,
                notes=(f"{degraded:.0%} of the window was unreadable",),
            )

        forward = self._establishes_adult(observations)
        backward = self._establishes_adult(list(reversed(observations)), reverse=True)

        if forward or backward:
            note = (
                "adult established only in the reverse pass - invisible to the "
                "live path by construction"
                if backward and not forward
                else "adult established in the buffered window"
            )
            return VerificationResult(
                outcome=VerificationOutcome.OVERTURN,
                frames_examined=len(frames),
                degraded_fraction=degraded,
                adult_found_forward=forward,
                adult_found_backward=backward,
                notes=(note,),
            )

        return VerificationResult(
            outcome=VerificationOutcome.PASS,
            frames_examined=len(frames),
            degraded_fraction=degraded,
            notes=("no adult established in either direction",),
        )

    # -- internals ---------------------------------------------------------

    def _degraded_fraction(self, observations) -> float:
        assessor = self.scene_assessor or SceneHealthAssessor()
        bad = sum(
            not assessor.assess(measure(frame.bgr, detections)).healthy
            for frame, detections in observations
        )
        return bad / len(observations) if observations else 0.0

    def _establishes_adult(self, observations, reverse: bool = False) -> bool:
        """Replay one direction through a fresh estimator; did it reach PRESENT?

        Timestamps are rebuilt for the reverse pass because the estimator's
        trailing windows require monotonic time. Intervals are preserved, so the
        reverse pass sees the same cadence rather than a uniform one - a gap in
        the footage must stay a gap.
        """
        estimator = self.estimator_factory()
        stamps = [frame.timestamp for frame, _ in observations]
        if reverse:
            base = stamps[0]
            stamps = [base - (t - base) for t in stamps]

        for (frame, detections), timestamp in zip(observations, stamps):
            adults = [d.confidence for d in detections if d.class_name == "adult"]
            children = [d for d in detections if d.class_name == "child"]
            state = estimator.update(
                EvidenceSample(
                    timestamp=timestamp,
                    adult_evidence=max(adults, default=0.0),
                    child_present=bool(children),
                    scene_healthy=True,
                )
            )
            if state is AdultState.PRESENT:
                return True
        return False
