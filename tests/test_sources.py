"""Time is real, and cameras come back."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import pytest

from nannycam.capture import FileSource, FrameGrabber, LiveSource, redact


def write_clip(path, fps, seconds):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(int(fps * seconds)):
        writer.write(np.full((48, 64, 3), i % 255, np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize("fps", [10, 24, 29.97, 60])
def test_a_file_lasts_as_long_as_it_lasts(tmp_path, fps):
    """The old code called every file 15 fps, so a 60 fps clip ran four times slow."""
    clip = write_clip(tmp_path / "c.mp4", fps, 6)
    frames = list(FileSource(clip, fps=5))
    assert frames[-1].timestamp == pytest.approx(6, abs=0.3)
    assert len(frames) == pytest.approx(30, abs=2)
    grabbed = list(FrameGrabber(str(clip)))
    assert grabbed[-1].timestamp == pytest.approx(6, abs=0.2)


def test_missing_and_broken_files_say_so(tmp_path):
    with pytest.raises(FileNotFoundError):
        FileSource(tmp_path / "nope.mp4")
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(RuntimeError):
        list(FileSource(bad))


def test_passwords_are_removed_from_urls():
    assert redact("rtsp://admin:s3cret@10.0.0.2:554/s") == "rtsp://***@10.0.0.2:554/s"
    assert "s3cret" not in redact("cannot open rtsp://admin:s3cret@10.0.0.2/s now")


class FakeCapture:
    """Yields ``frames`` pictures, then ends, hangs or repeats itself."""

    def __init__(self, frames=5, then="end", gate=None):
        self.left, self.then, self.gate = frames, then, gate
        self.n = 0

    def isOpened(self):  # noqa: N802 - OpenCV's name
        return self.then != "refuse"

    def read(self):
        time.sleep(0.005)
        if self.left <= 0:
            if self.then == "hang":
                self.gate.wait()
            if self.then != "repeat":
                return False, None
        else:
            self.n += 1
            self.left -= 1
        return True, np.full((16, 16, 3), self.n, np.uint8)

    def release(self):
        pass


def collect(source, seconds, until=None):
    frames, end = [], time.monotonic() + seconds
    while time.monotonic() < end and not (until and until(frames)):
        if (frame := source.read(0.05)) is not None:
            frames.append(frame)
    return frames


def test_reconnects_after_the_stream_ends():
    opened = []

    def opener(_):
        opened.append(1)
        return FakeCapture(frames=5)

    with LiveSource("cam", opener=opener, max_backoff_seconds=0.05) as source:
        collect(source, 5, until=lambda _: source.connections >= 3)
        assert source.connections >= 3


def test_keeps_trying_when_the_camera_refuses_then_accepts():
    tries = []

    def opener(_):
        tries.append(1)
        return FakeCapture(then="refuse") if len(tries) < 3 else FakeCapture(frames=10_000)

    with LiveSource("cam", opener=opener, max_backoff_seconds=0.05) as source:
        assert collect(source, 6, until=len)


def test_a_reader_that_never_returns_is_replaced():
    gate, made = threading.Event(), []

    def opener(_):
        made.append(1)
        return FakeCapture(3, "hang", gate) if len(made) == 1 else FakeCapture(10_000)

    with LiveSource("cam", opener=opener, stall_seconds=0.3) as source:
        collect(source, 4, until=lambda _: len(made) >= 2 and source.connections >= 2)
        assert source.connections >= 2
    gate.set()


def test_a_frozen_picture_counts_as_no_picture():
    with LiveSource("cam", opener=lambda _: FakeCapture(5, "repeat"),
                    frozen_seconds=0.3) as source:
        collect(source, 1.2)
        assert source.seconds_since_frame > 0.5
        assert "frozen" in source.last_error


def test_live_time_is_the_clock_not_a_frame_count():
    with LiveSource("cam", opener=lambda _: FakeCapture(10_000)) as source:
        began = time.monotonic()
        frames = collect(source, 0.5)
        assert frames[-1].timestamp - frames[0].timestamp == pytest.approx(
            time.monotonic() - began, abs=0.2
        )
