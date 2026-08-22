"""Tests for the baby-alone notification layer."""

from __future__ import annotations

from nannycam.notify import BabyAloneAlert, BabyAloneNotifier, format_baby_alone_message
from nannycam.types import PipelineEvent, SeverityTier


class _RecordingDispatcher:
    """Stand-in for AlertDispatcher that records dispatched events."""

    def __init__(self) -> None:
        self.events: list[PipelineEvent] = []

    def dispatch(self, event: PipelineEvent) -> None:
        self.events.append(event)


def _alert(tier: int = 1) -> BabyAloneAlert:
    return BabyAloneAlert(
        timestamp=42.0,
        tier=tier,
        duration_seconds=90.0,
        message="Baby alone for 90s",
        source_label="clip.mp4",
    )


def test_format_message_mentions_duration_and_tier():
    msg = format_baby_alone_message(120.0, tier=2)
    assert "120s" in msg
    assert "tier 2" in msg


def test_banner_sink_receives_alert():
    collected: list[BabyAloneAlert] = []
    notifier = BabyAloneNotifier(banner_sink=collected.append)
    notifier.notify(_alert())
    assert len(collected) == 1
    assert collected[0].duration_seconds == 90.0


def test_no_sinks_does_not_raise():
    BabyAloneNotifier().notify(_alert())  # both sinks None → no-op


def test_dispatcher_receives_pipeline_event_tier1():
    disp = _RecordingDispatcher()
    BabyAloneNotifier(alert_dispatcher=disp).notify(_alert(tier=1))
    assert len(disp.events) == 1
    ev = disp.events[0]
    assert ev.tier == SeverityTier.TIER_1
    assert ev.source == "isolation"
    assert ev.metadata["duration_seconds"] == 90.0
    assert ev.metadata["source_label"] == "clip.mp4"


def test_dispatcher_maps_tier2():
    disp = _RecordingDispatcher()
    BabyAloneNotifier(alert_dispatcher=disp).notify(_alert(tier=2))
    assert disp.events[0].tier == SeverityTier.TIER_2


def test_both_sinks_fire():
    collected: list[BabyAloneAlert] = []
    disp = _RecordingDispatcher()
    BabyAloneNotifier(banner_sink=collected.append, alert_dispatcher=disp).notify(_alert())
    assert len(collected) == 1
    assert len(disp.events) == 1
