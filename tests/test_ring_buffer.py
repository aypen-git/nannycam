"""Ring buffer: does the rolling window hold, and stay inside its memory bounds?

The buffer is what makes retrospective verification possible - re-reading the
past non-causally is the whole reason the escalation ladder has a gap between
PROBABLE and CONFIRMED. So the tests care about two things: that a requested
window comes back intact, and that the footprint is bounded in fact rather than
in expectation.
"""

from __future__ import annotations

import numpy as np
import pytest

from nannycam.capture.ring_buffer import FrameRingBuffer
from nannycam.types import Frame


def frame(index, fps=5.0, seed=None, size=(180, 320)):
    """A frame with real image content, so JPEG sizes are representative."""
    rng = np.random.default_rng(index if seed is None else seed)
    bgr = rng.integers(0, 255, (*size, 3), dtype=np.uint8)
    return Frame(index=index, timestamp=index / fps, bgr=bgr)


def flat_frame(index, value=128, fps=5.0, size=(180, 320)):
    """A uniform frame: compresses to almost nothing, unlike noise."""
    return Frame(
        index=index,
        timestamp=index / fps,
        bgr=np.full((*size, 3), value, dtype=np.uint8),
    )


def fill(buffer, n, maker=flat_frame):
    for i in range(n):
        buffer.append(maker(i))
    return buffer


class TestRetention:
    def test_holds_what_fits(self):
        b = fill(FrameRingBuffer(seconds=10, fps=5), 30)
        assert len(b) == 30

    def test_drops_oldest_beyond_capacity(self):
        b = fill(FrameRingBuffer(seconds=2, fps=5), 30)
        assert len(b) == 10
        assert [f.index for f in b][0] == 20

    def test_span_reflects_retained_footage(self):
        b = fill(FrameRingBuffer(seconds=2, fps=5), 30)
        assert b.span_seconds == pytest.approx(1.8, abs=0.01)

    def test_latest_is_the_newest_frame(self):
        b = fill(FrameRingBuffer(seconds=10, fps=5), 12)
        assert b.latest().index == 11

    def test_latest_is_none_when_empty(self):
        assert FrameRingBuffer(seconds=10, fps=5).latest() is None

    def test_clear_empties_it(self):
        b = fill(FrameRingBuffer(seconds=10, fps=5), 10)
        b.clear()
        assert len(b) == 0 and b.nbytes == 0

    def test_rejects_nonsense_configuration(self):
        with pytest.raises(ValueError):
            FrameRingBuffer(seconds=0, fps=5)
        with pytest.raises(ValueError):
            FrameRingBuffer(seconds=10, fps=0)


class TestWindowRetrieval:
    def test_window_returns_the_requested_span(self):
        b = fill(FrameRingBuffer(seconds=20, fps=5), 50)
        got = b.window(2.0, 4.0)
        assert [f.index for f in got] == list(range(10, 21))

    def test_window_is_inclusive_at_both_ends(self):
        b = fill(FrameRingBuffer(seconds=20, fps=5), 50)
        got = b.window(2.0, 2.0)
        assert [f.index for f in got] == [10]

    def test_around_spans_an_anchor(self):
        b = fill(FrameRingBuffer(seconds=20, fps=5), 50)
        got = b.around(anchor_s=5.0, before=1.0, after=1.0)
        assert [f.index for f in got] == list(range(20, 31))

    def test_a_window_past_the_retained_footage_returns_what_exists(self):
        """A short answer is useful; an exception is not."""
        b = fill(FrameRingBuffer(seconds=2, fps=5), 50)
        got = b.window(0.0, 100.0)
        assert len(got) == 10

    def test_empty_window_is_empty_not_an_error(self):
        b = fill(FrameRingBuffer(seconds=20, fps=5), 10)
        assert b.window(500.0, 600.0) == []

    def test_covers_reports_partial_windows_honestly(self):
        """The verifier turns a partial window into an inconclusive verdict."""
        b = fill(FrameRingBuffer(seconds=2, fps=5), 50)
        assert b.covers(9.0, 9.5) is True
        assert b.covers(0.0, 9.8) is False

    def test_covers_is_false_when_empty(self):
        assert FrameRingBuffer(seconds=10, fps=5).covers(0.0, 1.0) is False


class TestPixelFidelity:
    def test_decoded_frames_keep_their_identity(self):
        b = FrameRingBuffer(seconds=10, fps=5)
        b.append(flat_frame(7))
        got = b.window(1.4, 1.4)[0]
        assert got.index == 7
        assert got.timestamp == pytest.approx(1.4)

    def test_decoded_frames_keep_their_shape(self):
        b = FrameRingBuffer(seconds=10, fps=5)
        b.append(flat_frame(0, size=(240, 426)))
        assert b.latest().bgr.shape == (240, 426, 3)

    def test_encoding_is_good_enough_to_detect_on(self):
        """q85 is a compression choice, not a quality compromise for this use."""
        b = FrameRingBuffer(seconds=10, fps=5, jpeg_quality=85)
        original = flat_frame(0, value=200)
        b.append(original)
        assert np.abs(
            b.latest().bgr.astype(int) - original.bgr.astype(int)
        ).mean() < 2.0

    def test_raw_mode_round_trips_exactly(self):
        b = FrameRingBuffer(seconds=10, fps=5, jpeg_quality=None)
        original = frame(3)
        b.append(original)
        assert np.array_equal(b.latest().bgr, original.bgr)


class TestMemoryBounds:
    def test_encoding_is_dramatically_smaller_than_raw(self):
        raw = fill(FrameRingBuffer(seconds=10, fps=5, jpeg_quality=None), 40)
        enc = fill(FrameRingBuffer(seconds=10, fps=5, jpeg_quality=85), 40)
        assert enc.nbytes * 5 < raw.nbytes

    def test_byte_cap_bounds_a_pathological_scene(self):
        """The bound that matters. Frame count alone caps nothing.

        Noise is the worst case for JPEG - a busy, high-detail room. A buffer
        capped only on frame count would grow without limit exactly when the
        room is most active.
        """
        b = FrameRingBuffer(seconds=60, fps=5, jpeg_quality=85, max_bytes=200_000)
        for i in range(300):
            b.append(frame(i))
        assert b.nbytes <= 200_000
        assert len(b) < b.max_frames

    def test_frame_cap_applies_when_bytes_are_cheap(self):
        b = FrameRingBuffer(seconds=2, fps=5, jpeg_quality=85, max_bytes=10**9)
        fill(b, 100)
        assert len(b) == 10

    def test_byte_accounting_stays_true_after_eviction(self):
        b = FrameRingBuffer(seconds=2, fps=5, jpeg_quality=85)
        fill(b, 100, maker=frame)
        assert b.nbytes == sum(s.nbytes for s in b._frames)

    def test_never_evicts_below_one_frame(self):
        """Even an absurd cap must leave the most recent frame retrievable."""
        b = FrameRingBuffer(seconds=10, fps=5, jpeg_quality=85, max_bytes=1)
        b.append(frame(0))
        b.append(frame(1))
        assert len(b) == 1
        assert b.latest().index == 1


class TestRealisticFootprint:
    def test_ten_minute_buffer_fits_an_edge_device(self):
        """The sizing that drove the design: raw would be 2 GB per camera."""
        b = FrameRingBuffer(seconds=600, fps=5, jpeg_quality=85)
        for i in range(200):
            b.append(frame(i))
        projected = b.nbytes / len(b) * b.max_frames
        assert projected < 400e6, f"projected {projected/1e6:.0f} MB per camera"
