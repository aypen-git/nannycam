"""Notification layer for baby-alone alerts.

Deliberately thin for Stage 1: the anchor feature is *detecting* that a baby is
alone; this module is the seam where that detection turns into a notification.
Right now the only wired sink is an in-process banner callback (used by the
Streamlit workbench). :class:`~nannycam.alerts.AlertDispatcher` (Telegram /
webhook) can be attached for prod, but stays dormant until its credentials are
configured, so nothing external fires during dev.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Callable

from nannycam.types import PipelineEvent, SeverityTier


@dataclass(frozen=True)
class BabyAloneAlert:
    """A single 'baby alone too long' notification.

    Attributes:
        timestamp: Video/stream time (seconds) the threshold was crossed.
        tier: 1 = first alone-duration threshold, 2 = escalation threshold.
        duration_seconds: Continuous seconds the baby had been alone when it fired.
        message: Human-readable summary for banners / push messages.
        source_label: Where the feed came from (filename or camera URL), for context.
    """

    timestamp: float
    tier: int
    duration_seconds: float
    message: str
    source_label: str = "camera"


def format_baby_alone_message(duration_seconds: float, tier: int) -> str:
    """Build the standard alert wording shared by every sink."""
    urgency = "still alone" if tier >= 2 else "alone"
    # Sub-10s durations only occur in dev testing on short clips; show a decimal
    # there so it doesn't read as "0s". Prod thresholds are minutes.
    if duration_seconds < 10:
        dur = f"{duration_seconds:.1f}s"
    else:
        dur = f"{duration_seconds:.0f}s (~{duration_seconds / 60.0:.1f} min)"
    return f"Baby {urgency} for {dur} — tier {tier}"


# A banner sink is just "do something with this alert in the UI".
BannerSink = Callable[[BabyAloneAlert], None]


class BabyAloneNotifier:
    """Fan a :class:`BabyAloneAlert` out to whatever sinks are configured.

    Two independent sinks, either optional:

    * ``banner_sink`` — an in-process callback the Streamlit workbench uses to
      render an alert banner. This is the only sink active during dev.
    * ``alert_dispatcher`` — a :class:`~nannycam.alerts.AlertDispatcher` for prod
      Telegram / webhook delivery. It already no-ops when its own credentials are
      unset, so attaching it is safe even before real credentials exist.

    Example::

        notifier = BabyAloneNotifier(banner_sink=alerts.append)
        notifier.notify(alert)   # banner only

    Args:
        banner_sink: Callback invoked with each alert (e.g. ``list.append``).
        alert_dispatcher: Optional prod alert channel; dormant without credentials.
    """

    def __init__(
        self,
        banner_sink: BannerSink | None = None,
        alert_dispatcher: object | None = None,
    ) -> None:
        self.banner_sink = banner_sink
        self.alert_dispatcher = alert_dispatcher

    def notify(self, alert: BabyAloneAlert) -> None:
        """Deliver ``alert`` to every configured sink."""
        if self.banner_sink is not None:
            self.banner_sink(alert)

        if self.alert_dispatcher is not None:
            self.alert_dispatcher.dispatch(self._to_event(alert))

    @staticmethod
    def _to_event(alert: BabyAloneAlert) -> PipelineEvent:
        """Adapt a :class:`BabyAloneAlert` to the :class:`PipelineEvent` AlertDispatcher expects."""
        tier = SeverityTier.TIER_2 if alert.tier >= 2 else SeverityTier.TIER_1
        return PipelineEvent(
            event_id=str(uuid.uuid4()),
            timestamp=alert.timestamp,
            tier=tier,
            source="isolation",
            message=alert.message,
            metadata={
                "duration_seconds": alert.duration_seconds,
                "source_label": alert.source_label,
            },
        )
