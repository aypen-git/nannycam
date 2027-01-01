"""Where frames come from, and what time they happened.

Two sources with one rule between them: **timestamps are real seconds.**

``FileSource`` reads a recording. Time is the position in the recording, taken
from the file's own frame times, so a 24 fps clip and a 30 fps clip both measure
a minute as a minute however few frames are sampled from them.

``LiveSource`` reads a camera. Time is a monotonic clock read when the frame
arrived. A counter divided by an assumed frame rate drifts as soon as the camera
or the detector is slower than assumed.

``LiveSource`` also has to survive the camera. Reading happens on its own thread
because ``cv2.VideoCapture.read`` can block for a long time when a network camera
disappears, and a blocked reader must not be able to stop the program noticing.
"""

from __future__ import annotations

import logging
import os
import platform
import re
import threading
import time
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from nannycam.types import Frame

logger = logging.getLogger(__name__)

_CREDENTIALS = re.compile(r"(?<=://)[^/@\s]+@")


def redact(text: object) -> str:
    """Remove ``user:password@`` from any URL in ``text`` before it is shown."""
    return _CREDENTIALS.sub("***@", str(text))


def is_file_source(source: str) -> bool:
    return not source.isdigit() and "://" not in source


def open_capture(source: str) -> cv2.VideoCapture:
    """Open a camera index, stream URL or file, with timeouts on network streams."""
    if source.isdigit():
        if platform.system() == "Darwin":
            cap = cv2.VideoCapture(int(source), cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(int(source))
    if "://" in source:
        # RTSP over UDP loses packets on home Wi-Fi and smears the picture.
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        return cv2.VideoCapture(
            source,
            cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10_000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10_000],
        )
    return cv2.VideoCapture(source)


def file_fps(cap: cv2.VideoCapture) -> float:
    """The recording's own frame rate, or 30 when the container does not say."""
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    return fps if 1.0 <= fps <= 240.0 else 30.0


class FileSource:
    """Sample a recording at ``fps``, timestamped by position in the recording."""

    def __init__(self, path: str | Path, fps: float = 5.0) -> None:
        self.path = Path(path)
        self.fps = fps
        if not self.path.is_file():
            raise FileNotFoundError(f"No such video file: {self.path}")

    @property
    def duration(self) -> float:
        cap = cv2.VideoCapture(str(self.path))
        try:
            return max(0.0, cap.get(cv2.CAP_PROP_FRAME_COUNT) / file_fps(cap))
        finally:
            cap.release()

    def __iter__(self) -> Iterator[Frame]:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not read video file: {self.path}")
        native = file_fps(cap)
        interval = 1.0 / self.fps
        due, last, position, index = 0.0, -1.0, 0, 0
        try:
            while cap.grab():
                # Container time handles variable-rate phone clips. Some files
                # report zeros or go backwards; those fall back to frame count.
                stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if stamp <= last or (position > 0 and stamp <= 0):
                    stamp = max(position / native, last + 1.0 / native)
                position += 1
                last = stamp
                if stamp + 1e-6 < due:
                    continue
                ok, bgr = cap.retrieve()
                if not ok or bgr is None:
                    continue
                due = max(due + interval, stamp + interval * 0.5)
                yield Frame(index=index, timestamp=stamp, bgr=bgr)
                index += 1
        finally:
            cap.release()
        if index == 0:
            raise RuntimeError(f"No frames could be decoded from {self.path}")


class LiveSource:
    """Latest frame from a camera, on a thread that reconnects by itself.

    ``read()`` never blocks for longer than its timeout, and returns ``None`` when
    there is nothing new. ``seconds_since_frame`` is what the caller watches to
    decide the camera is offline.

    Args:
        source: Camera index as a string, or a stream URL.
        stall_seconds: Abandon a reader that has produced nothing for this long
            and start another. Covers a ``read()`` that never returns.
        frozen_seconds: Treat a picture that has not changed by a single pixel for
            this long as no picture. Real sensors are noisy; an exact repeat means
            the camera or recorder is replaying its last frame.
        opener: Opens the capture. Replaced in tests.
    """

    def __init__(
        self,
        source: str,
        stall_seconds: float = 30.0,
        frozen_seconds: float = 120.0,
        max_backoff_seconds: float = 5.0,
        opener: Callable[[str], object] = open_capture,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.source = source
        self.stall_seconds = stall_seconds
        self.frozen_seconds = frozen_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self._opener = opener
        self._clock = clock

        self._cond = threading.Condition()
        self._latest: tuple[float, np.ndarray] | None = None
        self._generation = 0
        self._closed = False
        self._started_at = 0.0
        self._reader_progress = 0.0
        self._last_frame_at: float | None = None
        self._last_change_at: float | None = None
        self._fingerprint: bytes | None = None
        self._index = 0
        self.connections = 0
        self.last_error = ""

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> LiveSource:
        self._started_at = self._clock()
        self._spawn()
        return self

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._generation += 1
            self._cond.notify_all()

    def __enter__(self) -> LiveSource:
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.close()

    # -- consumer ----------------------------------------------------------

    def read(self, timeout: float = 1.0) -> Frame | None:
        """The newest unseen frame, or ``None`` if none arrived in ``timeout``."""
        with self._cond:
            if self._latest is None and not self._closed:
                self._cond.wait(timeout)
            item, self._latest = self._latest, None
        self._replace_stuck_reader()
        if item is None:
            return None
        stamp, bgr = item
        frame = Frame(index=self._index, timestamp=stamp, bgr=bgr)
        self._index += 1
        return frame

    @property
    def seconds_since_frame(self) -> float:
        """Age of the last *usable* frame; counts from start if there was none."""
        since = self._last_frame_at if self._last_frame_at is not None else self._started_at
        return max(0.0, self._clock() - since)

    @property
    def frozen(self) -> bool:
        return (
            self._last_change_at is not None
            and self._clock() - self._last_change_at > self.frozen_seconds
        )

    # -- reader thread -----------------------------------------------------

    def _spawn(self) -> None:
        with self._cond:
            self._generation += 1
            generation = self._generation
        self._reader_progress = self._clock()
        threading.Thread(
            target=self._read_loop, args=(generation,), name="camera-reader", daemon=True
        ).start()

    def _replace_stuck_reader(self) -> None:
        if self._closed or self._clock() - self._reader_progress < self.stall_seconds:
            return
        logger.warning("Camera reader is stuck; starting another")
        self.last_error = "the camera stopped responding"
        self._spawn()

    def _current(self, generation: int) -> bool:
        return not self._closed and generation == self._generation

    def _read_loop(self, generation: int) -> None:
        backoff = 1.0
        while self._current(generation):
            cap = None
            got_frame = False
            try:
                cap = self._opener(self.source)
                self._reader_progress = self._clock()
                if not cap.isOpened():
                    self.last_error = "could not connect"
                else:
                    while self._current(generation):
                        ok, bgr = cap.read()
                        if not self._current(generation):
                            break
                        self._reader_progress = self._clock()
                        if not ok or bgr is None:
                            self.last_error = "the video stream ended"
                            break
                        if not got_frame:
                            got_frame = True
                            backoff = 1.0
                            self.connections += 1
                            logger.info("Camera connected: %s", redact(self.source))
                        self._publish(bgr)
            except Exception as exc:  # noqa: BLE001 - any camera fault means retry
                self.last_error = redact(exc)
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:  # noqa: BLE001
                        logger.debug("Releasing the camera failed", exc_info=True)

            if not self._current(generation):
                return
            logger.warning("Camera lost (%s); retrying in %.0fs", self.last_error, backoff)
            self._sleep(backoff, generation)
            backoff = min(self.max_backoff_seconds, backoff * 2)

    def _sleep(self, seconds: float, generation: int) -> None:
        deadline = self._clock() + seconds
        while self._current(generation) and self._clock() < deadline:
            self._reader_progress = self._clock()
            time.sleep(min(0.2, max(0.01, deadline - self._clock())))

    def _publish(self, bgr: np.ndarray) -> None:
        now = self._clock()
        fingerprint = bgr[::8, ::8].tobytes()
        if fingerprint != self._fingerprint:
            self._fingerprint = fingerprint
            self._last_change_at = now
        elif self.frozen:
            self.last_error = "the picture is frozen"
            return
        self._last_frame_at = now
        with self._cond:
            self._latest = (now, bgr)
            self._cond.notify_all()
