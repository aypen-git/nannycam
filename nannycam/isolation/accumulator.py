"""Isolation as credit that accrues and decays, not a timer that resets.

The shipped logic zeroes the count on a single adult-present frame. Two things
are wrong with that, and they are different problems.

The first is noise: one bad frame should not erase five minutes. The evidence
estimator upstream handles that, by refusing to call an adult present until one
is established.

The second survives even with perfect detection. An adult who genuinely crosses
the room for three seconds *is* present - and a hard reset therefore treats
three seconds of transit and an hour of attentive care as identical. That is a
product judgement, not a detection problem, and it is wrong. Supervision is not
a boolean.

So credit accrues while the child is alone and *decays* while an adult is
present, at ``K`` times real time. At the default ``K = 6``, ten seconds of
established adult presence erases sixty seconds of credit, while a three-second
transit erases eighteen. Attentive care still clears the count quickly; a
glance does not.

Credit stays in seconds rather than being normalised to ``[0, 1]``. "Isolation
credit reached 247 s" is a sentence that can be defended in an incident review;
a score of 0.79 is not. A normalised score is the better eventual model and is
deferred to v2 deliberately - it carries free parameters that cannot be fitted
until pilot data exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from nannycam.isolation.evidence import AdultState


class IsolationStage(IntEnum):
    """Rungs of the escalation ladder.

    Ordered, so a stage can be compared: ``stage >= IsolationStage.PROBABLE``.
    Reaching a stage is not sending a message - notification policy sits
    downstream and applies its own gate, including retrospective verification
    before anything reaches a parent.
    """

    IDLE = 0
    POSSIBLE = 1     # worth retaining the buffer for
    PROBABLE = 2     # worth spending verifier compute on
    CONFIRMED = 3    # worth a notification, if verification agrees
    ESCALATED = 4    # worth a secondary contact


@dataclass(frozen=True)
class StageEvent:
    """Emitted when an episode reaches a rung it has not reached before."""

    stage: IsolationStage
    timestamp: float
    credit_seconds: float


@dataclass(frozen=True)
class IsolationStatus:
    """Per-sample view of the accumulator, for logging and display."""

    timestamp: float
    credit_seconds: float
    stage: IsolationStage
    accruing: bool
    frozen: bool
    discontinuity: bool = False
    events: tuple[StageEvent, ...] = ()


class IsolationAccumulator:
    """Leaky isolation credit plus the escalation ladder.

    Args:
        decay_k: Multiple of real time at which established adult presence
            erases credit.
        child_absent_grace_seconds: Child undetected longer than this ends the
            episode. Shorter gaps freeze rather than clear it.
        possible/probable/confirmed/escalated_seconds: Ladder thresholds, which
            must be strictly increasing.
        headroom: Credit is clamped to ``escalated_seconds * headroom`` so a
            long genuine episode cannot bank hours of credit that would take
            minutes of adult presence to burn off.
    """

    def __init__(
        self,
        decay_k: float = 6.0,
        child_absent_grace_seconds: float = 30.0,
        possible_seconds: float = 15.0,
        probable_seconds: float = 60.0,
        confirmed_seconds: float = 120.0,
        escalated_seconds: float = 600.0,
        headroom: float = 1.5,
        max_sample_gap_seconds: float = 2.0,
    ) -> None:
        rungs = [possible_seconds, probable_seconds, confirmed_seconds, escalated_seconds]
        if any(b <= a for a, b in zip(rungs, rungs[1:])):
            raise ValueError(f"ladder thresholds must strictly increase, got {rungs}")
        if max_sample_gap_seconds <= 0:
            raise ValueError("max_sample_gap_seconds must be positive")

        self.decay_k = decay_k
        self.child_absent_grace_seconds = child_absent_grace_seconds
        self.max_sample_gap_seconds = max_sample_gap_seconds
        self._thresholds = {
            IsolationStage.POSSIBLE: possible_seconds,
            IsolationStage.PROBABLE: probable_seconds,
            IsolationStage.CONFIRMED: confirmed_seconds,
            IsolationStage.ESCALATED: escalated_seconds,
        }
        self._ceiling = escalated_seconds * headroom

        self._credit = 0.0
        self._last_timestamp: float | None = None
        self._child_last_seen: float | None = None
        self._high_water = IsolationStage.IDLE

    @property
    def credit_seconds(self) -> float:
        return self._credit

    @property
    def possible_seconds(self) -> float:
        return self._thresholds[IsolationStage.POSSIBLE]

    @property
    def probable_seconds(self) -> float:
        return self._thresholds[IsolationStage.PROBABLE]

    @property
    def stage(self) -> IsolationStage:
        return self._stage_for(self._credit)

    def update(
        self,
        timestamp: float,
        adult_state: AdultState,
        child_present: bool,
    ) -> IsolationStatus:
        """Advance the credit by one sample and return the resulting status."""
        dt = 0.0 if self._last_timestamp is None else max(0.0, timestamp - self._last_timestamp)
        self._last_timestamp = timestamp
        if child_present:
            self._child_last_seen = timestamp

        accruing = False
        frozen = False

        # A gap between samples is a gap in evidence, and evidence is the only
        # thing that may move the credit. Without this clamp a dropped RTSP
        # connection returns with dt equal to the whole outage and banks it as
        # isolation in a single step - a five-minute network fault would walk
        # straight past CONFIRMED to ESCALATED on footage nobody ever saw.
        # Freeze instead, and say so, so the pipeline can log the discontinuity
        # rather than silently trusting the number that follows it.
        discontinuity = dt > self.max_sample_gap_seconds
        if discontinuity:
            # Restart the grace period rather than forgetting the child. With no
            # last-seen time an empty room after an outage would hold its credit
            # forever, and the next child to walk in would inherit it.
            self._child_last_seen = timestamp
            return IsolationStatus(
                timestamp=timestamp,
                credit_seconds=round(self._credit, 3),
                stage=self.stage,
                accruing=False,
                frozen=True,
                discontinuity=True,
                events=(),
            )

        if adult_state is AdultState.UNKNOWN:
            # Freeze. Resetting would let intermittent camera trouble postpone a
            # real alert indefinitely; accruing would let a camera that cannot
            # see invent one. Freezing asserts only what is true: nothing was
            # learned from this sample.
            frozen = True
        elif self._child_gone_for_good(timestamp):
            # The child left. Not isolation any more, and not a pause in one.
            self._credit = 0.0
        elif not child_present:
            # Inside the grace period: the child is probably still there and
            # merely undetected. Neither accrue a claim we cannot support nor
            # discard an episode over a detection gap.
            frozen = True
        elif adult_state is AdultState.ABSENT:
            self._credit = min(self._ceiling, self._credit + dt)
            accruing = True
        else:  # AdultState.PRESENT
            self._credit = max(0.0, self._credit - self.decay_k * dt)

        events = self._advance_ladder(timestamp)
        return IsolationStatus(
            timestamp=timestamp,
            credit_seconds=round(self._credit, 3),
            stage=self.stage,
            accruing=accruing,
            frozen=frozen,
            discontinuity=False,
            events=events,
        )

    def set_credit(self, seconds: float) -> None:
        """Overwrite the credit, honouring a verifier verdict.

        The ladder decides and the pipeline applies: an OVERTURN demotes the
        episode to the POSSIBLE band, a SCENE_DEGRADED clears it outright. The
        ladder's own high-water mark is what prevents a demoted episode from
        re-notifying as it climbs back, so this deliberately does not reset it.
        """
        self._credit = max(0.0, seconds)

    def reset(self) -> None:
        self._credit = 0.0
        self._last_timestamp = None
        self._child_last_seen = None
        self._high_water = IsolationStage.IDLE

    # -- internals ---------------------------------------------------------

    def _child_gone_for_good(self, now: float) -> bool:
        if self._child_last_seen is None:
            return False
        return (now - self._child_last_seen) > self.child_absent_grace_seconds

    def _stage_for(self, credit: float) -> IsolationStage:
        stage = IsolationStage.IDLE
        for candidate, threshold in self._thresholds.items():
            if credit >= threshold:
                stage = candidate
        return stage

    def _advance_ladder(self, timestamp: float) -> tuple[StageEvent, ...]:
        """Emit one event per rung newly reached in this episode.

        The high-water mark clears only when credit returns to zero, so an
        episode that dips and recovers does not re-notify. Credit decaying to
        nothing is what ends an episode; anything less is the same one.
        """
        if self._credit <= 0.0:
            self._high_water = IsolationStage.IDLE
            return ()

        stage = self.stage
        if stage <= self._high_water:
            return ()

        newly = [s for s in IsolationStage if self._high_water < s <= stage]
        self._high_water = stage
        return tuple(
            StageEvent(stage=s, timestamp=timestamp, credit_seconds=round(self._credit, 3))
            for s in newly
        )
