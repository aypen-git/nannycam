"""Fuse module events into Tier 0–3 severity levels."""

from __future__ import annotations

import uuid
from collections import deque

from nannycam.audio.cry_classifier import UnattendedCryingEvent
from nannycam.impact.impact_gate import ImpactGateResult
from nannycam.presence.isolation_monitor import IsolationEvent, IsolationEventKind
from nannycam.types import PipelineEvent, SeverityTier


class EventScorer:
    """Map isolation, crying, and impact signals to tiered pipeline events.

    Rule table (Week 7)
    -------------------
    * **Tier 0** — single weak signal (impact gate partial hit, log only).
    * **Tier 1** — isolation tier 1 **or** unattended crying past threshold.
    * **Tier 2** — impact gate fully confirmed **or** isolation tier 2.
    * **Tier 3** — ``repeat_count`` tier-2 events within ``repeat_window_minutes``.

    Pure rule logic — no model inference inside this class.

    Example::

        scorer = EventScorer()
        for event in scorer.ingest_isolation(iso_event):
            alerts.dispatch(event)

    Args:
        repeat_window_minutes: Rolling window for tier-3 escalation.
        repeat_count: Number of tier-2 events in the window that triggers tier 3.
    """

    def __init__(
        self,
        repeat_window_minutes: float = 30.0,
        repeat_count: int = 2,
    ) -> None:
        self.repeat_window_seconds = repeat_window_minutes * 60.0
        self.repeat_count = repeat_count
        self._recent_tier2: deque[float] = deque()

    def ingest_isolation(self, event: IsolationEvent) -> list[PipelineEvent]:
        """Score an isolation event from :class:`~nannycam.presence.IsolationMonitor`."""
        if event.kind == IsolationEventKind.TIER1:
            return [self._make(event.timestamp, SeverityTier.TIER_1, "isolation", "Baby alone (tier 1)")]
        pipeline = self._make(event.timestamp, SeverityTier.TIER_2, "isolation", "Baby alone (tier 2)")
        return self._maybe_escalate(pipeline)

    def ingest_crying(self, event: UnattendedCryingEvent) -> list[PipelineEvent]:
        """Score an unattended-crying event from :class:`~nannycam.audio.CryAccumulator`."""
        msg = f"Unattended crying ({event.accumulated_seconds:.0f}s)"
        return [self._make(event.timestamp, SeverityTier.TIER_1, "crying", msg)]

    def ingest_impact(
        self,
        result: ImpactGateResult,
        timestamp: float,
        *,
        action_confirmed: bool = False,
    ) -> list[PipelineEvent]:
        """Score an impact-gate result, optionally confirmed by action-recognition model."""
        if not result.proximity_hit and not result.velocity_hit:
            return []

        if result.triggered and action_confirmed:
            pipeline = self._make(
                timestamp,
                SeverityTier.TIER_2,
                "impact",
                "Impact/shake confirmed",
                metadata={"confidence": result.confidence},
            )
            return self._maybe_escalate(pipeline)

        if result.triggered:
            return [
                self._make(
                    timestamp,
                    SeverityTier.TIER_0,
                    "impact",
                    "Impact gate partial (awaiting confirmation)",
                    metadata={"confidence": result.confidence},
                )
            ]

        return [
            self._make(
                timestamp,
                SeverityTier.TIER_0,
                "impact",
                "Weak impact signal",
                metadata={"confidence": result.confidence},
            )
        ]

    def _maybe_escalate(self, event: PipelineEvent) -> list[PipelineEvent]:
        """Track tier-2 events and emit an additional tier-3 if threshold met."""
        self._recent_tier2.append(event.timestamp)
        cutoff = event.timestamp - self.repeat_window_seconds
        while self._recent_tier2 and self._recent_tier2[0] < cutoff:
            self._recent_tier2.popleft()

        if len(self._recent_tier2) >= self.repeat_count:
            tier3 = self._make(
                event.timestamp,
                SeverityTier.TIER_3,
                event.source,
                f"Repeated {event.source} alerts (tier 3)",
                metadata={"repeat_count": len(self._recent_tier2)},
            )
            return [event, tier3]
        return [event]

    def _make(
        self,
        timestamp: float,
        tier: SeverityTier,
        source: str,
        message: str,
        *,
        metadata: dict | None = None,
    ) -> PipelineEvent:
        return PipelineEvent(
            event_id=str(uuid.uuid4()),
            timestamp=timestamp,
            tier=tier,
            source=source,
            message=message,
            metadata=metadata or {},
        )
