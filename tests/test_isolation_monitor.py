"""Tests for IsolationMonitor — baby-alone timer state machine."""

from __future__ import annotations

import pytest

from nannycam.presence import IsolationMonitor
from nannycam.presence.isolation_monitor import IsolationEventKind
from nannycam.types import PresenceFrame


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _frame(ts: float, baby: bool, adult: bool) -> PresenceFrame:
    return PresenceFrame(timestamp=ts, baby_present=baby, adult_present=adult)


def _feed(monitor: IsolationMonitor, frames: list[PresenceFrame]):
    events = []
    for f in frames:
        events.extend(monitor.update(f))
    return events


# ---------------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------------

def test_rejects_tier2_not_greater_than_tier1():
    with pytest.raises(ValueError):
        IsolationMonitor(tier1_minutes=10, tier2_minutes=5)


def test_accepts_valid_thresholds():
    m = IsolationMonitor(tier1_minutes=5, tier2_minutes=15)
    assert m.tier1_seconds == 300.0
    assert m.tier2_seconds == 900.0


# ---------------------------------------------------------------------------
# No event when adult is present
# ---------------------------------------------------------------------------

def test_no_event_when_adult_present():
    m = IsolationMonitor(tier1_minutes=1/60, tier2_minutes=2/60)
    events = _feed(m, [
        _frame(0, baby=True, adult=True),
        _frame(10, baby=True, adult=True),
        _frame(60, baby=True, adult=True),
    ])
    assert events == []


def test_no_event_when_baby_absent():
    m = IsolationMonitor(tier1_minutes=1/60, tier2_minutes=2/60)
    events = _feed(m, [
        _frame(0, baby=False, adult=False),
        _frame(60, baby=False, adult=False),
    ])
    assert events == []


# ---------------------------------------------------------------------------
# Tier 1 fires
# ---------------------------------------------------------------------------

def test_tier1_fires_after_threshold():
    # tier1 = 1 second
    m = IsolationMonitor(tier1_minutes=1/60, tier2_minutes=2/60)
    events = _feed(m, [
        _frame(0.0, baby=True, adult=False),
        _frame(1.5, baby=True, adult=False),   # 1.5 s alone → tier1
    ])
    assert len(events) == 1
    assert events[0].kind == IsolationEventKind.TIER1


def test_tier1_does_not_fire_before_threshold():
    m = IsolationMonitor(tier1_minutes=1/60, tier2_minutes=2/60)
    events = _feed(m, [
        _frame(0.0, baby=True, adult=False),
        _frame(0.5, baby=True, adult=False),   # only 0.5 s
    ])
    assert events == []


def test_tier1_fires_exactly_once_per_episode():
    m = IsolationMonitor(tier1_minutes=1/60, tier2_minutes=2/60)
    events = _feed(m, [
        _frame(0.0, baby=True, adult=False),
        _frame(1.5, baby=True, adult=False),   # tier1
        _frame(2.0, baby=True, adult=False),   # still alone — no duplicate
        _frame(3.0, baby=True, adult=False),
    ])
    tier1_events = [e for e in events if e.kind == IsolationEventKind.TIER1]
    assert len(tier1_events) == 1


# ---------------------------------------------------------------------------
# Tier 2 fires
# ---------------------------------------------------------------------------

def test_tier2_fires_after_threshold():
    m = IsolationMonitor(tier1_minutes=1/60, tier2_minutes=2/60)
    events = _feed(m, [
        _frame(0.0, baby=True, adult=False),
        _frame(2.5, baby=True, adult=False),   # 2.5 s → both tier1 and tier2
    ])
    kinds = {e.kind for e in events}
    assert IsolationEventKind.TIER2 in kinds


def test_tier2_fires_exactly_once_per_episode():
    m = IsolationMonitor(tier1_minutes=1/60, tier2_minutes=2/60)
    events = _feed(m, [
        _frame(0.0, baby=True, adult=False),
        _frame(2.5, baby=True, adult=False),
        _frame(5.0, baby=True, adult=False),
        _frame(10.0, baby=True, adult=False),
    ])
    tier2_events = [e for e in events if e.kind == IsolationEventKind.TIER2]
    assert len(tier2_events) == 1


# ---------------------------------------------------------------------------
# Adult returns — timer resets
# ---------------------------------------------------------------------------

def test_timer_resets_when_adult_returns():
    m = IsolationMonitor(tier1_minutes=1/60, tier2_minutes=2/60)
    events = _feed(m, [
        _frame(0.0, baby=True, adult=False),
        _frame(0.5, baby=True, adult=False),   # 0.5 s — no tier1 yet
        _frame(0.6, baby=True, adult=True),    # adult returns → reset
        _frame(0.7, baby=True, adult=False),   # adult leaves again → new episode
        _frame(1.0, baby=True, adult=False),   # 0.3 s into new episode — no tier1
    ])
    assert events == []


def test_new_episode_starts_after_adult_returns_and_leaves():
    m = IsolationMonitor(tier1_minutes=1/60, tier2_minutes=2/60)
    events = _feed(m, [
        # Episode 1: baby alone → tier1
        _frame(0.0, baby=True, adult=False),
        _frame(1.5, baby=True, adult=False),
        # Adult returns, episode ends
        _frame(2.0, baby=True, adult=True),
        # Episode 2: baby alone again → tier1 fires again
        _frame(3.0, baby=True, adult=False),
        _frame(4.5, baby=True, adult=False),
    ])
    tier1_events = [e for e in events if e.kind == IsolationEventKind.TIER1]
    assert len(tier1_events) == 2


# ---------------------------------------------------------------------------
# Baby leaves — timer resets
# ---------------------------------------------------------------------------

def test_timer_resets_when_baby_leaves():
    m = IsolationMonitor(tier1_minutes=1/60, tier2_minutes=2/60)
    events = _feed(m, [
        _frame(0.0, baby=True, adult=False),
        _frame(0.5, baby=True, adult=False),
        _frame(0.6, baby=False, adult=False),  # baby gone → reset
        _frame(0.7, baby=True, adult=False),   # new episode starts
        _frame(1.0, baby=True, adult=False),   # only 0.3 s in new episode
    ])
    assert events == []


# ---------------------------------------------------------------------------
# Event metadata
# ---------------------------------------------------------------------------

def test_event_carries_correct_timestamp():
    m = IsolationMonitor(tier1_minutes=1/60, tier2_minutes=2/60)
    events = _feed(m, [
        _frame(100.0, baby=True, adult=False),
        _frame(101.5, baby=True, adult=False),
    ])
    assert events[0].timestamp == 101.5


def test_event_carries_duration_seconds():
    m = IsolationMonitor(tier1_minutes=1/60, tier2_minutes=2/60)
    events = _feed(m, [
        _frame(0.0, baby=True, adult=False),
        _frame(1.5, baby=True, adult=False),
    ])
    assert events[0].duration_seconds == pytest.approx(1.5)
