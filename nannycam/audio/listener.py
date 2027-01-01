"""Listen for crying without keeping any sound.

Audio lives in one buffer about a second long. It is scored and overwritten. There
is no code path here that writes audio to disk, to a log or to the network.
"""

from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import threading
import time
from typing import Callable, Iterator

import numpy as np

from nannycam.audio.cry_classifier import SAMPLE_RATE, WINDOW_SAMPLES, CryClassifier
from nannycam.capture.source import redact
from nannycam.types import CrySample

logger = logging.getLogger(__name__)

# A muted or permission-denied microphone delivers perfect zeros. A real one, in a
# silent room, never does.
DEAD_SILENCE_SECONDS = 60.0


def ffmpeg_windows(source: str, realtime: bool = True) -> Iterator[np.ndarray]:
    """Sound from a stream or file, as fixed windows of mono 16 kHz samples."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed, so camera sound cannot be read")
    command = ["ffmpeg", "-nostdin", "-loglevel", "error"]
    if source.startswith("rtsp"):
        command += ["-rtsp_transport", "tcp"]
    command += ["-i", source, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"]
    process = subprocess.Popen(  # noqa: S603 - fixed program, no shell
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    # A read from a stalled camera blocks forever, so a watchdog ends the process.
    progress = [time.monotonic()]
    done = threading.Event()

    def watchdog() -> None:
        while not done.wait(2):
            if realtime and time.monotonic() - progress[0] > 30:
                process.kill()
                return

    threading.Thread(target=watchdog, daemon=True).start()
    size = WINDOW_SAMPLES * 2
    got = False
    try:
        while chunk := process.stdout.read(size):
            progress[0] = time.monotonic()
            got = True
            yield np.frombuffer(chunk[: len(chunk) // 2 * 2], np.int16).astype(np.float32) / 32768
        if not got:
            detail = process.stderr.read(400).decode(errors="replace").strip()
            raise RuntimeError(detail.splitlines()[-1] if detail else "this source has no sound")
    finally:
        done.set()
        process.kill()
        process.wait()


def microphone_windows(device: int | None = None) -> Iterator[np.ndarray]:
    """Sound from a local microphone."""
    import sounddevice

    blocks: queue.Queue = queue.Queue(maxsize=8)

    def callback(data, _frames, _time, _status) -> None:
        try:
            blocks.put_nowait(data[:, 0].copy())
        except queue.Full:
            pass  # scoring fell behind; the newest second matters more than all of them

    with sounddevice.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32",
        blocksize=WINDOW_SAMPLES, device=device, callback=callback,
    ):
        while True:
            try:
                yield blocks.get(timeout=30)
            except queue.Empty:
                raise RuntimeError("the microphone stopped delivering sound") from None


def windows_for(audio_source: str, video_source: str) -> Iterator[np.ndarray]:
    if audio_source == "camera":
        if video_source.isdigit():
            raise RuntimeError('a webcam has no sound of its own; set AUDIO_SOURCE=mic')
        return ffmpeg_windows(video_source)
    if audio_source.startswith("mic"):
        _, _, index = audio_source.partition(":")
        return microphone_windows(int(index) if index else None)
    raise ValueError(f'AUDIO_SOURCE must be off, camera, mic or mic:<n>, not "{audio_source}"')


class CryListener:
    """Background thread: windows in, :class:`CrySample` out, reconnecting on failure.

    ``failing_for`` is how long there has been no usable sound. The monitor turns
    that into an alert, because a dead microphone and a quiet baby sound the same.
    """

    def __init__(
        self,
        classifier: CryClassifier,
        open_windows: Callable[[], Iterator[np.ndarray]],
        clock: Callable[[], float] = time.monotonic,
        retry_seconds: float = 10.0,
    ) -> None:
        self.classifier = classifier
        self.open_windows = open_windows
        self.samples: queue.Queue[CrySample] = queue.Queue(maxsize=600)
        self.last_error = ""
        self.last_score = 0.0
        self._clock = clock
        self._retry = retry_seconds
        self._stop = threading.Event()
        self._last_good = clock()
        self._last_nonzero = clock()

    def start(self) -> CryListener:
        self.classifier.load()
        threading.Thread(target=self._run, name="cry-listener", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()

    @property
    def failing_for(self) -> float:
        now = self._clock()
        silent = now - self._last_nonzero
        return max(now - self._last_good, silent if silent > DEAD_SILENCE_SECONDS else 0.0)

    def drain(self) -> list[CrySample]:
        out = []
        while True:
            try:
                out.append(self.samples.get_nowait())
            except queue.Empty:
                return out

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                for window in self.open_windows():
                    if self._stop.is_set():
                        return
                    self._score(window)
                self.last_error = "the sound stream ended"
            except Exception as exc:  # noqa: BLE001 - any audio fault means retry
                self.last_error = redact(exc)
            logger.warning("No sound (%s); retrying in %.0fs", self.last_error, self._retry)
            self._stop.wait(self._retry)

    def _score(self, window: np.ndarray) -> None:
        now = self._clock()
        if np.any(window):
            self._last_nonzero = now
        elif now - self._last_nonzero > DEAD_SILENCE_SECONDS:
            self.last_error = "the microphone delivers only silence; check its permission or mute"
        sample = self.classifier.classify(window, now)
        self._last_good = now
        self.last_score = sample.confidence
        try:
            self.samples.put_nowait(sample)
        except queue.Full:
            logger.warning("Cry results are not being read")
