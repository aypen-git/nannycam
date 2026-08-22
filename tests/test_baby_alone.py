"""Tests for the baby-alone detection core (pure logic, no model / video)."""

from __future__ import annotations

from nannycam.baby_alone import (
    BabyAloneDetector,
    PresenceTrace,
    derive_presence,
    evaluate_isolation,
)
from nannycam.notify import BabyAloneNotifier
from nannycam.types import Detection


def _det(cls: str) -> Detection:
    return Detection(class_name=cls, confidence=0.9, x1=0, y1=0, x2=10, y2=10)


def _trace(index: int, ts: float, baby: bool, adult: bool) -> PresenceTrace:
    dets = []
    if baby:
        dets.append(_det("child"))
    if adult:
        dets.append(_det("adult"))
    return PresenceTrace(index, ts, dets, baby, adult)


# --- derive_presence -------------------------------------------------------

def test_derive_presence_baby_only():
    assert derive_presence([_det("child")]) == (True, False)


def test_derive_presence_person_counts_as_adult():
    assert derive_presence([_det("person")]) == (False, True)


def test_derive_presence_empty():
    assert derive_presence([]) == (False, False)


# --- BabyAloneDetector -----------------------------------------------------

def test_alone_elapsed_accumulates():
    d = BabyAloneDetector(tier1_seconds=5, tier2_seconds=10)
    d.update(_trace(0, 0.0, baby=True, adult=False))
    s = d.update(_trace(1, 3.0, baby=True, adult=False))
    assert s.alone is True
    assert s.isolation_elapsed_seconds == 3.0
    assert s.tier == 0


def test_tier1_fires_once_at_threshold():
    d = BabyAloneDetector(tier1_seconds=5, tier2_seconds=10)
    fired = []
    for i, ts in enumerate([0.0, 4.0, 6.0, 7.0]):
        s = d.update(_trace(i, ts, baby=True, adult=False))
        fired.extend(s.alerts)
    tier1_alerts = [a for a in fired if a.tier == 1]
    assert len(tier1_alerts) == 1
    assert tier1_alerts[0].duration_seconds >= 5


def test_tier2_escalation_fires():
    d = BabyAloneDetector(tier1_seconds=5, tier2_seconds=10)
    last = None
    for i, ts in enumerate([0.0, 6.0, 11.0]):
        last = d.update(_trace(i, ts, baby=True, adult=False))
    # at ts=11 elapsed=11 >= tier2 → current tier 2
    assert last.tier == 2


def test_adult_return_resets_episode():
    d = BabyAloneDetector(tier1_seconds=5, tier2_seconds=10)
    d.update(_trace(0, 0.0, baby=True, adult=False))
    d.update(_trace(1, 4.0, baby=True, adult=False))
    # adult returns
    s_reset = d.update(_trace(2, 5.0, baby=True, adult=True))
    assert s_reset.alone is False
    assert s_reset.isolation_elapsed_seconds == 0.0
    # baby alone again — timer restarts from here
    s_new = d.update(_trace(3, 6.0, baby=True, adult=False))
    assert s_new.isolation_elapsed_seconds == 0.0


def test_no_baby_is_not_alone():
    d = BabyAloneDetector(tier1_seconds=5, tier2_seconds=10)
    s = d.update(_trace(0, 0.0, baby=False, adult=False))
    assert s.alone is False
    assert s.tier == 0


def test_tier2_must_exceed_tier1():
    try:
        BabyAloneDetector(tier1_seconds=10, tier2_seconds=5)
    except ValueError:
        return
    raise AssertionError("expected ValueError when tier2 <= tier1")


# --- evaluate_isolation + notifier ----------------------------------------

def test_evaluate_isolation_fires_notifier():
    traces = [_trace(i, float(i), baby=True, adult=False) for i in range(12)]
    collected = []
    notifier = BabyAloneNotifier(banner_sink=collected.append)
    statuses = evaluate_isolation(traces, tier1_seconds=5, tier2_seconds=10, notifier=notifier)
    assert len(statuses) == 12
    tiers = {a.tier for a in collected}
    assert tiers == {1, 2}  # both thresholds crossed exactly once


def test_evaluate_isolation_quiet_when_adult_present():
    traces = [_trace(i, float(i), baby=True, adult=True) for i in range(20)]
    collected = []
    notifier = BabyAloneNotifier(banner_sink=collected.append)
    evaluate_isolation(traces, tier1_seconds=5, tier2_seconds=10, notifier=notifier)
    assert collected == []
