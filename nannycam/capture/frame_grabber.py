"""RTSP / file frame ingestion with a fixed-size circular buffer."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from nannycam.capture.ring_buffer import FrameRingBuffer
from nannycam.types import Frame


class FrameGrabber:
    """Read frames from an RTSP URL or local video file and maintain a ring buffer.

    Auto-detects the source type: paths that exist on disk are opened as files;
    everything else is treated as an RTSP/network stream.

    Example::

        grabber = FrameGrabber("sample.mp4", buffer_seconds=30, fps=15)
        for frame in grabber:
            detections = detector.detect(frame)
        grabber.dump_clip(seconds_before=10, seconds_after=5, output_path="clip.mp4")

    Args:
        source: RTSP URL or local video file path.
        buffer_seconds: Ring-buffer capacity in seconds of footage.
        fps: Target frames-per-second (used for buffer sizing and clip timing).
    """

    def __init__(
        self,
        source: str,
        buffer_seconds: int = 30,
        fps: int = 15,
        jpeg_quality: int | None = None,
    ) -> None:
        self.source = source
        self.fps = fps
        # jpeg_quality=None keeps raw frames, which is what a 30-second dev
        # buffer wants. Production sets a quality: at the 10-minute buffer the
        # v1 architecture calls for, raw frames are 2.05 GB per camera against
        # 0.14 GB encoded - four raw cameras exceed an entire 8 GB device.
        self._buffer = FrameRingBuffer(
            seconds=buffer_seconds, fps=fps, jpeg_quality=jpeg_quality
        )
        self._cap: cv2.VideoCapture | None = None
        self._frame_index = 0
        self._is_file = Path(source).exists()

    def open(self) -> None:
        """Open the video source. Raises ``RuntimeError`` if OpenCV cannot connect.

        A bare integer string (e.g. ``"0"``) is treated as a local webcam index,
        so the same class serves a dev file, a prod RTSP URL, and a webcam.
        """
        source: int | str = int(self.source) if self.source.isdigit() else self.source
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")

    def close(self) -> None:
        """Release the underlying OpenCV capture."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def read(self) -> Frame | None:
        """Read one frame, push it into the ring buffer, and return it.

        Returns:
            A :class:`~nannycam.types.Frame`, or ``None`` when the stream ends
            (file EOF) or a frame cannot be decoded.
        """
        if self._cap is None:
            self.open()

        assert self._cap is not None
        ok, bgr = self._cap.read()
        if not ok:
            return None

        timestamp = self._frame_index / self.fps
        frame = Frame(index=self._frame_index, timestamp=timestamp, bgr=bgr.copy())
        self._buffer.append(frame)
        self._frame_index += 1
        return frame

    def __iter__(self) -> Iterator[Frame]:
        """Yield frames until the source is exhausted or ``read()`` returns ``None``."""
        while True:
            frame = self.read()
            if frame is None:
                break
            yield frame

    def dump_clip(
        self,
        seconds_before: float,
        seconds_after: float,
        output_path: str | Path,
    ) -> Path:
        """Write a clip spanning ``seconds_before`` .. ``seconds_after`` around now.

        Uses frames currently held in the ring buffer plus any frames read while
        waiting for the post-trigger window (file sources only).

        Args:
            seconds_before: How many seconds of pre-trigger footage to include.
            seconds_after: How many seconds of post-trigger footage to include.
            output_path: Destination ``.mp4`` path.

        Returns:
            Resolved output path.

        Raises:
            RuntimeError: If the buffer is empty or the writer cannot be opened.
        """
        if not self._buffer:
            raise RuntimeError("Buffer is empty — read at least one frame first.")

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        anchor_ts = self._buffer.latest().timestamp
        start_ts = anchor_ts - seconds_before
        end_ts = anchor_ts + seconds_after

        selected = self._buffer.window(start_ts, end_ts)

        # For live streams, read forward until we cover seconds_after.
        frames_needed = int(seconds_after * self.fps)
        while (
            not self._is_file
            and len(selected) < len(self._buffer.window(start_ts, float("inf"))) + frames_needed
        ):
            extra = self.read()
            if extra is None:
                break
            if extra.timestamp <= end_ts:
                selected.append(extra)

        if not selected:
            raise RuntimeError("No frames fall within the requested clip window.")

        h, w = selected[0].bgr.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output), fourcc, self.fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {output}")

        for frame in selected:
            writer.write(frame.bgr)
        writer.release()
        return output.resolve()

    def __enter__(self) -> FrameGrabber:
        self.open()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
