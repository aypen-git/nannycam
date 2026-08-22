"""The rolling window of recent footage that alerts and verification read from.

Two consumers, both needing the past rather than the present: the parent clip
(+/-5 minutes around an alert) and the retrospective verifier, which re-reads the
buffered window *non-causally* and so is a strictly stronger detector than the
live path on the same frames.

Frames are stored JPEG-encoded, and on an edge box that is not an optimisation
but a feasibility requirement. Measured on our own footage at 356x640::

    raw       668 KB/frame ->  2.05 GB per camera for 10 min at 5 fps
    jpeg q85   44 KB/frame ->  0.14 GB      (15.1x smaller, 0.6 ms to encode)

Four cameras of raw frames exceed an entire 8 GB device; four encoded fit in
half a gigabyte. Encoding costs about 0.3% of one core at 5 fps, and the
verifier's job survives q85 comfortably - it is re-running a detector, not
grading image quality.

**Both bounds are enforced, and the byte bound is the one that matters.** JPEG
size varies with scene content: a busy, high-detail room encodes several times
larger than an empty one. A buffer capped only on frame count therefore has no
memory ceiling at all, and would grow exactly when the room is most active. The
byte cap is what makes the footprint predictable rather than typical.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

from nannycam.types import Frame

# Quality 85 sits at the knee: 15x smaller than raw, and visually near-identical
# for a detector re-read. Dropping to 70 buys another 30% for a real quality
# cost, and 95 costs 6x the encode time for size we do not need.
DEFAULT_JPEG_QUALITY = 85


@dataclass(frozen=True)
class _Stored:
    """One buffered frame, kept encoded until somebody actually wants pixels."""

    index: int
    timestamp: float
    payload: np.ndarray   # JPEG bytes, or a raw BGR array when encoded is False
    encoded: bool

    @property
    def nbytes(self) -> int:
        return int(self.payload.nbytes)

    def decode(self) -> Frame:
        bgr = cv2.imdecode(self.payload, cv2.IMREAD_COLOR) if self.encoded else self.payload
        return Frame(index=self.index, timestamp=self.timestamp, bgr=bgr)


class FrameRingBuffer:
    """Fixed-duration, memory-bounded store of recent frames.

    Args:
        seconds: Footage to retain.
        fps: Expected frame rate, used with ``seconds`` for the frame-count bound.
        jpeg_quality: Encoder quality. ``None`` stores raw frames, which is
            useful in tests and indefensible in production.
        max_bytes: Hard memory ceiling. Oldest frames are evicted first when it
            is reached, whatever the frame count says. Defaults to twice the
            expected encoded size, so ordinary variation never trims the window
            but a pathological scene still cannot grow without limit.

    Iterating yields decoded :class:`~nannycam.types.Frame` objects oldest-first.
    Decoding is deferred to the point of use, so buffering itself never pays it.
    """

    def __init__(
        self,
        seconds: float,
        fps: float,
        jpeg_quality: int | None = DEFAULT_JPEG_QUALITY,
        max_bytes: int | None = None,
    ) -> None:
        if seconds <= 0 or fps <= 0:
            raise ValueError(f"seconds and fps must be positive (got {seconds}, {fps})")
        self.seconds = seconds
        self.fps = fps
        self.jpeg_quality = jpeg_quality
        self.max_frames = max(1, int(round(seconds * fps)))
        # 50 KB/frame is roughly what q85 produces at our resolutions; doubling
        # it leaves headroom for a busy scene without leaving the cap notional.
        self.max_bytes = max_bytes if max_bytes is not None else self.max_frames * 50_000 * 2

        self._frames: deque[_Stored] = deque()
        self._nbytes = 0

    # -- writing -----------------------------------------------------------

    def append(self, frame: Frame) -> None:
        """Store one frame, evicting the oldest to stay inside both bounds."""
        if self.jpeg_quality is None:
            payload = frame.bgr.copy()
        else:
            ok, encoded = cv2.imencode(
                ".jpg", frame.bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
            )
            if not ok:
                raise RuntimeError(f"failed to encode frame {frame.index}")
            payload = encoded

        stored = _Stored(
            index=frame.index,
            timestamp=frame.timestamp,
            payload=payload,
            encoded=self.jpeg_quality is not None,
        )
        self._frames.append(stored)
        self._nbytes += stored.nbytes

        while len(self._frames) > self.max_frames or (
            self._nbytes > self.max_bytes and len(self._frames) > 1
        ):
            self._nbytes -= self._frames.popleft().nbytes

    def clear(self) -> None:
        self._frames.clear()
        self._nbytes = 0

    # -- reading -----------------------------------------------------------

    def window(self, start_s: float, end_s: float) -> list[Frame]:
        """Decoded frames whose timestamps fall in ``[start_s, end_s]``.

        The verifier's entry point. Returns whatever part of the requested span
        the buffer still holds rather than failing when the window reaches back
        past the retained footage - a short answer is useful, an exception is not.
        """
        return [s.decode() for s in self._frames if start_s <= s.timestamp <= end_s]

    def around(self, anchor_s: float, before: float, after: float) -> list[Frame]:
        """Decoded frames spanning ``anchor - before`` .. ``anchor + after``."""
        return self.window(anchor_s - before, anchor_s + after)

    def latest(self) -> Frame | None:
        return self._frames[-1].decode() if self._frames else None

    def covers(self, start_s: float, end_s: float) -> bool:
        """Whether the buffer spans the whole requested window.

        The verifier needs this: a partial window is grounds for an inconclusive
        verdict, not for a confident one drawn from half the evidence.
        """
        if not self._frames:
            return False
        return self._frames[0].timestamp <= start_s and self._frames[-1].timestamp >= end_s

    # -- introspection -----------------------------------------------------

    def __len__(self) -> int:
        return len(self._frames)

    def __iter__(self) -> Iterator[Frame]:
        return (s.decode() for s in self._frames)

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def span_seconds(self) -> float:
        if len(self._frames) < 2:
            return 0.0
        return self._frames[-1].timestamp - self._frames[0].timestamp
