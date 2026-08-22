"""Integration tests for the isolation-detection pipeline.

Tests the full wiring: FrameGrabber → detector → IsolationMonitor → events.
Uses a scripted fake detector so tests are fast and deterministic, but the
real FrameGrabber reads actual frames from the test fixture.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from nannycam.capture import FrameGrabber
from nannycam.pipeline import run_isolation_pipeline
from nannycam.presence.isolation_monitor import IsolationEventKind
from nannycam.types import Detection, Frame, PresenceFrame

FIXTURE = Path(__file__).parent.parent / "nannycam/test-fixtures/m2-res_640p.mp4"
FPS = 30


# ---------------------------------------------------------------------------
# Fake detector helpers
# ---------------------------------------------------------------------------

def _make_detector(detections_per_frame: list[list[Detection]]):
    """Return a mock PersonBabyDetector yielding scripted detections."""
    call_count = 0

    def detect(frame: Frame) -> list[Detection]:
        nonlocal call_count
        idx = min(call_count, len(detections_per_frame) - 1)
        call_count += 1
        return detections_per_frame[idx]

    mock = MagicMock()
    mock.detect.side_effect = detect
    return mock


def _baby_det() -> Detection:
    return Detection("child", 0.9, 10, 10, 60, 80)


def _adult_det() -> Detection:
    return Detection("adult", 0.9, 0, 0, 200, 400)


# ---------------------------------------------------------------------------
# Pipeline wiring tests
# ---------------------------------------------------------------------------

def test_pipeline_returns_no_events_when_adult_always_present():
    """Adult present every frame → isolation never starts."""
    n_frames = 60
    detector = _make_detector([[_baby_det(), _adult_det()]] * n_frames)

    events = run_isolation_pipeline(
        source=str(FIXTURE),
        detector=detector,
        tier1_seconds=1.0,
        tier2_seconds=2.0,
        max_frames=n_frames,
        fps=FPS,
    )
    assert events == []


def test_pipeline_fires_tier1_when_baby_alone_long_enough():
    """Baby alone for >tier1_seconds → Tier1 isolation event."""
    # tier1 = 1 s = 30 frames at 30 fps
    n_frames = 60
    detector = _make_detector([[_baby_det()]] * n_frames)  # adult never present

    events = run_isolation_pipeline(
        source=str(FIXTURE),
        detector=detector,
        tier1_seconds=1.0,
        tier2_seconds=2.0,
        max_frames=n_frames,
        fps=FPS,
    )
    kinds = [e.kind for e in events]
    assert IsolationEventKind.TIER1 in kinds


def test_pipeline_fires_tier2_when_baby_alone_even_longer():
    n_frames = 90  # 3 seconds at 30 fps
    detector = _make_detector([[_baby_det()]] * n_frames)

    events = run_isolation_pipeline(
        source=str(FIXTURE),
        detector=detector,
        tier1_seconds=1.0,
        tier2_seconds=2.0,
        max_frames=n_frames,
        fps=FPS,
    )
    kinds = [e.kind for e in events]
    assert IsolationEventKind.TIER1 in kinds
    assert IsolationEventKind.TIER2 in kinds


def test_pipeline_resets_timer_when_adult_returns():
    """Adult returns mid-video → timer resets → no tier1 in second solo stretch."""
    # 20 frames baby alone, then adult, then 20 more frames baby alone
    # tier1 = 1 s = 30 frames — neither solo stretch is long enough
    sequence = (
        [[_baby_det()]] * 20        # 0.67 s alone
        + [[_baby_det(), _adult_det()]] * 5   # adult returns
        + [[_baby_det()]] * 20       # 0.67 s alone again — still under tier1
    )
    detector = _make_detector(sequence)

    events = run_isolation_pipeline(
        source=str(FIXTURE),
        detector=detector,
        tier1_seconds=1.0,
        tier2_seconds=2.0,
        max_frames=len(sequence),
        fps=FPS,
    )
    assert events == []


def test_pipeline_no_events_when_no_baby_detected():
    """No baby detected → isolation monitor never starts → no events."""
    n_frames = 60
    detector = _make_detector([[_adult_det()]] * n_frames)

    events = run_isolation_pipeline(
        source=str(FIXTURE),
        detector=detector,
        tier1_seconds=1.0,
        tier2_seconds=2.0,
        max_frames=n_frames,
        fps=FPS,
    )
    assert events == []


def test_pipeline_events_have_valid_timestamps():
    n_frames = 60
    detector = _make_detector([[_baby_det()]] * n_frames)

    events = run_isolation_pipeline(
        source=str(FIXTURE),
        detector=detector,
        tier1_seconds=1.0,
        tier2_seconds=2.0,
        max_frames=n_frames,
        fps=FPS,
    )
    for ev in events:
        assert ev.timestamp >= 0
        assert ev.duration_seconds > 0
