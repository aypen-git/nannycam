"""Tests for FrameGrabber — ring buffer, frame metadata, clip dump."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from nannycam.capture import FrameGrabber
from nannycam.types import Frame

# Real test fixture — 356×640, 30 fps, 748 frames (~25 s).
FIXTURE = Path(__file__).parent.parent / "nannycam/test-fixtures/m2-res_640p.mp4"
FPS = 30
TOTAL_FRAMES = 748


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_n(grabber: FrameGrabber, n: int) -> list[Frame]:
    frames = []
    for _ in range(n):
        f = grabber.read()
        if f is None:
            break
        frames.append(f)
    return frames


# ---------------------------------------------------------------------------
# Basic reading
# ---------------------------------------------------------------------------

def test_read_returns_frame_with_correct_type(tmp_path):
    grabber = FrameGrabber(str(FIXTURE), fps=FPS)
    frame = grabber.read()
    assert isinstance(frame, Frame)
    grabber.close()


def test_frame_index_starts_at_zero(tmp_path):
    grabber = FrameGrabber(str(FIXTURE), fps=FPS)
    frame = grabber.read()
    assert frame.index == 0
    grabber.close()


def test_frame_indices_increment_by_one():
    grabber = FrameGrabber(str(FIXTURE), fps=FPS)
    frames = _read_n(grabber, 5)
    assert [f.index for f in frames] == [0, 1, 2, 3, 4]
    grabber.close()


def test_frame_timestamps_equal_index_over_fps():
    grabber = FrameGrabber(str(FIXTURE), fps=FPS)
    frames = _read_n(grabber, 5)
    for f in frames:
        assert f.timestamp == pytest.approx(f.index / FPS)
    grabber.close()


def test_read_returns_none_at_eof():
    grabber = FrameGrabber(str(FIXTURE), fps=FPS)
    # exhaust the file
    while grabber.read() is not None:
        pass
    assert grabber.read() is None
    grabber.close()


# ---------------------------------------------------------------------------
# Iterator
# ---------------------------------------------------------------------------

def test_iter_yields_all_frames():
    grabber = FrameGrabber(str(FIXTURE), fps=FPS)
    count = sum(1 for _ in grabber)
    grabber.close()
    assert count == TOTAL_FRAMES


def test_iter_stops_cleanly_without_raising():
    grabber = FrameGrabber(str(FIXTURE), fps=FPS)
    frames = list(grabber)
    grabber.close()
    assert len(frames) == TOTAL_FRAMES


# ---------------------------------------------------------------------------
# Ring buffer capacity
# ---------------------------------------------------------------------------

def test_buffer_does_not_exceed_capacity():
    buffer_seconds = 2
    grabber = FrameGrabber(str(FIXTURE), buffer_seconds=buffer_seconds, fps=FPS)
    list(grabber)  # exhaust
    grabber.close()
    assert len(grabber._buffer) <= buffer_seconds * FPS


def test_buffer_holds_most_recent_frames():
    buffer_seconds = 2
    grabber = FrameGrabber(str(FIXTURE), buffer_seconds=buffer_seconds, fps=FPS)
    list(grabber)
    grabber.close()
    # All buffered frames must come from the end of the file
    for f in grabber._buffer:
        assert f.index >= TOTAL_FRAMES - buffer_seconds * FPS


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------

def test_context_manager_opens_and_closes():
    with FrameGrabber(str(FIXTURE), fps=FPS) as grabber:
        frame = grabber.read()
        assert frame is not None
    # After __exit__, _cap should be None (closed)
    assert grabber._cap is None


# ---------------------------------------------------------------------------
# Invalid source
# ---------------------------------------------------------------------------

def test_open_raises_on_nonexistent_file():
    grabber = FrameGrabber("/nonexistent/path/video.mp4", fps=FPS)
    with pytest.raises(RuntimeError, match="Failed to open"):
        grabber.open()


# ---------------------------------------------------------------------------
# dump_clip
# ---------------------------------------------------------------------------

def test_dump_clip_raises_when_buffer_empty(tmp_path):
    grabber = FrameGrabber(str(FIXTURE), fps=FPS)
    with pytest.raises(RuntimeError, match="Buffer is empty"):
        grabber.dump_clip(2, 2, tmp_path / "clip.mp4")
    grabber.close()


def test_dump_clip_creates_mp4_file(tmp_path):
    grabber = FrameGrabber(str(FIXTURE), buffer_seconds=10, fps=FPS)
    _read_n(grabber, FPS * 5)  # read 5 s into buffer
    out = tmp_path / "clip.mp4"
    result = grabber.dump_clip(seconds_before=2, seconds_after=0, output_path=out)
    grabber.close()
    assert result.exists()
    assert result.suffix == ".mp4"


def test_dump_clip_returns_resolved_path(tmp_path):
    grabber = FrameGrabber(str(FIXTURE), buffer_seconds=10, fps=FPS)
    _read_n(grabber, FPS * 5)
    out = tmp_path / "clip.mp4"
    result = grabber.dump_clip(2, 0, out)
    grabber.close()
    assert result == out.resolve()


def test_dump_clip_produces_readable_video(tmp_path):
    grabber = FrameGrabber(str(FIXTURE), buffer_seconds=10, fps=FPS)
    _read_n(grabber, FPS * 5)
    out = tmp_path / "clip.mp4"
    grabber.dump_clip(2, 0, out)
    grabber.close()

    cap = cv2.VideoCapture(str(out))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert frame_count > 0


def test_dump_clip_respects_seconds_before(tmp_path):
    grabber = FrameGrabber(str(FIXTURE), buffer_seconds=10, fps=FPS)
    _read_n(grabber, FPS * 5)
    out = tmp_path / "clip.mp4"
    grabber.dump_clip(seconds_before=2, seconds_after=0, output_path=out)
    grabber.close()

    cap = cv2.VideoCapture(str(out))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    # Allow ±1 frame tolerance for FPS rounding
    assert abs(frame_count - FPS * 2) <= FPS + 1
