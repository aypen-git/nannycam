"""Isolation timer logic — Scenario B anchor feature.

.. deprecated:: Superseded by ``nannycam.isolation``. One adult-looking frame resets
   this timer. Nothing in the product uses it; it stays for older scripts and tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from nannycam.types import PresenceFrame


class IsolationEventKind(Enum):
    TIER1 = "tier1"
    TIER2 = "tier2"


@dataclass(frozen=True)
class IsolationEvent:
    """Emitted when continuous baby-alone time crosses a configured threshold."""

    kind: IsolationEventKind
    timestamp: float
    duration_seconds: float


class IsolationMonitor:
    """Track how long a baby is alone and emit tiered isolation events.

    State machine
    -------------
    * **Idle** — baby not present, or baby present with an adult present.
    * **Isolating** — baby present, no adult; isolation timer running.
    * Timer resets to zero whenever an adult reappears while the baby is still present.
    * Timer pauses (resets) when the baby leaves the frame entirely.

    Events
    ------
    * ``Tier1Event`` — isolation duration ≥ ``tier1_minutes``.
    * ``Tier2Event`` — isolation duration ≥ ``tier2_minutes`` (fires once per episode).

    Each threshold fires at most once per isolation episode.  A new episode begins
    after an adult returns and leaves again.

    Example::

        monitor = IsolationMonitor(tier1_minutes=5, tier2_minutes=15)
        for pf in presence_stream:
            for event in monitor.update(pf):
                scorer.ingest_isolation(event)

    Args:
        tier1_minutes: First alert threshold (minutes, baby alone).
        tier2_minutes: Second alert threshold (minutes, baby alone).
    """

    def __init__(self, tier1_minutes: float = 5.0, tier2_minutes: float = 15.0) -> None:
        if tier2_minutes <= tier1_minutes:
            raise ValueError("tier2_minutes must be greater than tier1_minutes")
        self.tier1_seconds = tier1_minutes * 60.0
        self.tier2_seconds = tier2_minutes * 60.0

        self._isolating = False
        self._isolation_start: float | None = None
        self._tier1_fired = False
        self._tier2_fired = False

    def update(self, frame: PresenceFrame) -> list[IsolationEvent]:
        """Ingest one presence sample and return any newly triggered events.

        Args:
            frame: Per-frame ``baby_present`` / ``adult_present`` booleans with timestamp.

        Returns:
            Zero or more :class:`IsolationEvent` instances (tier1 and/or tier2).
        """
        events: list[IsolationEvent] = []

        if not frame.baby_present:
            self._reset_episode()
            return events

        if frame.adult_present:
            self._reset_episode()
            return events

        # Baby present, no adult → isolation
        if not self._isolating:
            self._isolating = True
            self._isolation_start = frame.timestamp
            self._tier1_fired = False
            self._tier2_fired = False

        assert self._isolation_start is not None
        duration = frame.timestamp - self._isolation_start

        if not self._tier1_fired and duration >= self.tier1_seconds:
            self._tier1_fired = True
            events.append(
                IsolationEvent(
                    kind=IsolationEventKind.TIER1,
                    timestamp=frame.timestamp,
                    duration_seconds=duration,
                )
            )

        if not self._tier2_fired and duration >= self.tier2_seconds:
            self._tier2_fired = True
            events.append(
                IsolationEvent(
                    kind=IsolationEventKind.TIER2,
                    timestamp=frame.timestamp,
                    duration_seconds=duration,
                )
            )

        return events

    def _reset_episode(self) -> None:
        self._isolating = False
        self._isolation_start = None
        self._tier1_fired = False
        self._tier2_fired = False
