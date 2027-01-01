"""Turn noisy per-frame detections into a stable belief about the adult.

The detector misses a present adult in roughly a third of frames on
deployment-representative footage, and worse in hard scenes. Read frame by
frame that is catastrophic; read over a window it is merely noisy. The job here
is to spend the window well.

Three states, and the third is the point:

``PRESENT``
    An adult is established in the scene.
``ABSENT``
    An adult is established as *not* in the scene.
``UNKNOWN``
    Neither is established. Not seeing an adult is not the same as no adult
    being there, and this state is what keeps those apart. Nothing downstream
    may treat ``UNKNOWN`` as ``ABSENT``.

Transitions are asymmetric, and the asymmetry is the safety argument. Entering
``PRESENT`` resets isolation, so an error there produces *silence* - a missed
alert. Entering ``ABSENT`` starts the clock, so an error there produces a false
alert. Silence is the worse failure, so ``PRESENT`` is the harder state to enter
and both are harder than a single frame.

Windows are trailing fractions rather than consecutive runs. Requiring
consecutive detections to confirm a returning adult is unachievable at realistic
recall - the adult would simply never register.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

# Evidence above this counts as "an adult was seen in this frame". Not exposed
# as an operator setting: it is coupled to the detector's own confidence
# threshold, and tuning the two independently produces combinations that mean
# nothing. Move both together or neither.
EVIDENCE_THRESHOLD = 0.5

# A trailing window that has only just begun refilling - after startup, or after
# the scene was degraded - cannot support a claim either way. Until it spans this
# fraction of its nominal length the state holds at UNKNOWN, which is the honest
# answer rather than a confident one drawn from three samples.
MIN_WINDOW_COVERAGE = 0.5


class AdultState(Enum):
    UNKNOWN = "unknown"
    PRESENT = "present"
    ABSENT = "absent"


@dataclass(frozen=True)
class EvidenceSample:
    """One sampled frame's contribution to the belief.

    Args:
        timestamp: Seconds since stream start. Drives the trailing windows, so
            it must be monotonic; wall-clock jitter is fine, reordering is not.
        adult_evidence: Strongest adult signal in the frame, in ``[0, 1]``.
            Typically the max over live adult tracks of confidence weighted by
            recency. Raw confidence, never a binarised flag - the aggregation
            below is what turns it into a decision.
        child_present: Whether a child was detected. Carried through rather than
            used here; the accumulator needs it.
        scene_healthy: False when the scene assessor cannot vouch for the frame.
            Unhealthy samples are discarded rather than counted, because a frame
            we cannot read is not evidence of absence.
    """

    timestamp: float
    adult_evidence: float
    child_present: bool = False
    scene_healthy: bool = True


class AdultStateEstimator:
    """Asymmetric hysteresis over trailing windows of adult evidence.

    Args:
        enter_window_seconds: Trailing window for declaring the adult returned.
        enter_fraction: Fraction of that window needing adult evidence.
        exit_window_seconds: Trailing window for declaring the adult gone.
        exit_fraction: Fraction of that window that must *lack* adult evidence.

    Between the two conditions the state simply holds. That gap is the
    hysteresis band, and a configuration without one oscillates every frame -
    the exact flicker this class exists to remove. ``PipelineConfig`` rejects
    such a configuration at load time.
    """

    def __init__(
        self,
        enter_window_seconds: float = 10.0,
        enter_fraction: float = 0.5,
        exit_window_seconds: float = 20.0,
        exit_fraction: float = 0.9,
    ) -> None:
        # The two fractions count opposite things - enter_fraction counts frames
        # WITH adult evidence, exit_fraction counts frames WITHOUT - so they are
        # not directly comparable. Entering PRESENT needs evidence in at least
        # enter_fraction of frames; entering ABSENT needs evidence in at most
        # (1 - exit_fraction). A band exists only when the second is below the
        # first, otherwise there is an overlap where both conditions hold and the
        # state is decided by evaluation order rather than by the evidence.
        if (1.0 - exit_fraction) >= enter_fraction:
            raise ValueError(
                "no hysteresis band: entering PRESENT needs evidence in "
                f"{enter_fraction:.0%} of frames, but entering ABSENT tolerates it "
                f"in {1 - exit_fraction:.0%}. Require (1 - exit_fraction) < "
                f"enter_fraction (got enter={enter_fraction}, exit={exit_fraction})"
            )
        self.enter_window_seconds = enter_window_seconds
        self.enter_fraction = enter_fraction
        self.exit_window_seconds = exit_window_seconds
        self.exit_fraction = exit_fraction

        self._window: deque[tuple[float, bool]] = deque()
        self._state = AdultState.UNKNOWN

    @property
    def state(self) -> AdultState:
        return self._state

    def observed_fractions(self) -> tuple[float | None, float | None]:
        """Share of each trailing window carrying adult evidence, for display.

        The two numbers the state is actually derived from. Exposed because a
        state with no visible reason is untunable: "ABSENT" tells an operator
        nothing, "adult seen in 8% of the last 20s, needs under 10%" tells them
        which way to move the threshold. ``None`` means the window is too thin
        to support a claim.
        """
        if not self._window:
            return (None, None)
        now = self._window[-1][0]
        return (
            self._fraction(now, self.enter_window_seconds),
            self._fraction(now, self.exit_window_seconds),
        )

    def update(self, sample: EvidenceSample) -> AdultState:
        """Fold one sample in and return the resulting state."""
        if not sample.scene_healthy:
            # Discard rather than record. A frame the assessor will not vouch
            # for is not evidence of an absent adult, and counting it as one is
            # how a blinded camera manufactures an isolation alert. The window
            # still ages out by timestamp below, so a long outage empties it and
            # the state falls back to UNKNOWN on its own.
            self._expire(sample.timestamp)
            self._state = AdultState.UNKNOWN
            return self._state

        self._window.append((sample.timestamp, sample.adult_evidence >= EVIDENCE_THRESHOLD))
        self._expire(sample.timestamp)

        now = sample.timestamp
        seen_enter = self._fraction(now, self.enter_window_seconds)
        seen_exit = self._fraction(now, self.exit_window_seconds)

        if seen_enter is not None and seen_enter >= self.enter_fraction:
            self._state = AdultState.PRESENT
        elif seen_exit is not None and (1.0 - seen_exit) >= self.exit_fraction:
            self._state = AdultState.ABSENT
        # Otherwise hold: inside the hysteresis band, or the window is too thin
        # to support either claim.
        return self._state

    def reset(self) -> None:
        self._window.clear()
        self._state = AdultState.UNKNOWN

    # -- internals ---------------------------------------------------------

    def _expire(self, now: float) -> None:
        horizon = now - max(self.enter_window_seconds, self.exit_window_seconds)
        while self._window and self._window[0][0] < horizon:
            self._window.popleft()

    def _fraction(self, now: float, window_seconds: float) -> float | None:
        """Fraction of samples in the trailing window carrying adult evidence.

        Returns None when the window is too sparsely covered to mean anything,
        which the caller reads as "hold the current state".
        """
        cutoff = now - window_seconds
        inside = [seen for stamp, seen in self._window if stamp >= cutoff]
        if not inside:
            return None
        span = now - min(stamp for stamp, _ in self._window if stamp >= cutoff)
        if span < window_seconds * MIN_WINDOW_COVERAGE:
            return None
        return sum(inside) / len(inside)


class ChildPresenceEstimator:
    """Is a child in the room, given a detector that misses some frames?

    The accumulator freezes while the child is unseen. Fed raw frames, that makes
    the clock run at the speed of the detector's recall: a child found in half the
    frames takes twice as long to alert on. A short trailing window bridges those
    misses, and because it asks for a *fraction* rather than any single sighting,
    a rare false child box in an empty room does not become a child.

    Args:
        window_seconds: Trailing window. Short, so a child who really leaves stops
            counting within a few seconds.
        min_fraction: Share of the window in which a child must be seen.
    """

    def __init__(self, window_seconds: float = 4.0, min_fraction: float = 0.2) -> None:
        self.window_seconds = window_seconds
        self.min_fraction = min_fraction
        self._window: deque[tuple[float, bool]] = deque()

    def update(self, timestamp: float, child_seen: bool, scene_healthy: bool = True) -> bool:
        if scene_healthy:
            self._window.append((timestamp, child_seen))
        while self._window and self._window[0][0] < timestamp - self.window_seconds:
            self._window.popleft()
        if not self._window:
            return False
        return sum(seen for _, seen in self._window) / len(self._window) >= self.min_fraction

    def reset(self) -> None:
        self._window.clear()
