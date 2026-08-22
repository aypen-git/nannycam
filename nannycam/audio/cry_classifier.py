"""Cry detection and unattended-crying episode accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nannycam.types import CrySample


@dataclass(frozen=True)
class UnattendedCryingEvent:
    """Emitted when accumulated cry time crosses threshold with no adult present."""

    timestamp: float
    accumulated_seconds: float
    adult_present: bool


class CryClassifier:
    """Classify short audio windows as cry / no-cry.

    Week 5 trains a small CNN exported to ONNX; this class loads that model and
    exposes a single ``classify`` entry point.  Until weights exist, a threshold
    stub returns ``is_crying=False``.

    Example::

        classifier = CryClassifier("models/cry_classifier.onnx")
        sample = classifier.classify(audio_window, timestamp=12.5)

    Args:
        model_path: Path to ONNX (or future TFLite) weights.
        window_seconds: Expected input duration in seconds.
        sample_rate: Audio sample rate in Hz.
        confidence_threshold: Minimum probability to label as crying.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        window_seconds: float = 2.0,
        sample_rate: int = 16_000,
        confidence_threshold: float = 0.5,
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.window_seconds = window_seconds
        self.sample_rate = sample_rate
        self.confidence_threshold = confidence_threshold
        self._session = None

    def load(self) -> None:
        """Load ONNX runtime session when model file is available."""
        if self.model_path is None or not self.model_path.exists():
            return
        try:
            import onnxruntime as ort

            self._session = ort.InferenceSession(str(self.model_path))
        except ImportError:
            pass  # onnxruntime optional until Week 5

    def classify(self, audio: np.ndarray, timestamp: float) -> CrySample:
        """Classify one audio window.

        Args:
            audio: 1-D float32 PCM samples (mono, ``sample_rate`` Hz).
            timestamp: Wall-clock or stream timestamp for the window centre.

        Returns:
            :class:`~nannycam.types.CrySample` with ``is_crying`` and ``confidence``.
        """
        if self._session is None:
            self.load()

        if self._session is not None:
            # Placeholder inference path — replace with log-mel preprocessing in Week 5
            input_name = self._session.get_inputs()[0].name
            mel = self._to_log_mel(audio)
            logits = self._session.run(None, {input_name: mel})[0]
            prob = float(self._sigmoid(logits.ravel()[0]))
        else:
            prob = 0.0

        return CrySample(
            timestamp=timestamp,
            is_crying=prob >= self.confidence_threshold,
            confidence=prob,
        )

    def _to_log_mel(self, audio: np.ndarray) -> np.ndarray:
        """Convert PCM to a log-mel spectrogram batch (stub shape for ONNX)."""
        # Real implementation uses librosa in Week 5 training pipeline
        n_mels = 64
        n_frames = 64
        return np.zeros((1, 1, n_mels, n_frames), dtype=np.float32)

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + np.exp(-x))


class CryAccumulator:
    """Group cry samples into episodes and detect unattended crying.

    Consecutive cry windows separated by less than ``gap_seconds`` belong to the
    same episode.  An :class:`UnattendedCryingEvent` is emitted when accumulated
    cry duration in an episode exceeds ``threshold_seconds`` **and**
    ``adult_present`` has been false for the entire episode.

    Example::

        acc = CryAccumulator(gap_seconds=10, threshold_seconds=30)
        event = acc.update(CrySample(...), adult_present=False)

    Args:
        gap_seconds: Silence gap that ends the current episode.
        threshold_seconds: Accumulated cry time required to trigger an event.
    """

    def __init__(self, gap_seconds: float = 10.0, threshold_seconds: float = 30.0) -> None:
        self.gap_seconds = gap_seconds
        self.threshold_seconds = threshold_seconds

        self._episode_start: float | None = None
        self._last_cry_ts: float | None = None
        self._accumulated = 0.0
        self._adult_seen_in_episode = False
        self._event_fired = False

    def update(self, sample: CrySample, adult_present: bool) -> UnattendedCryingEvent | None:
        """Ingest one classifier output.

        Args:
            sample: Cry / no-cry classification for a short window.
            adult_present: Whether an adult is in frame at this timestamp.

        Returns:
            :class:`UnattendedCryingEvent` when threshold crossed, else ``None``.
        """
        if adult_present:
            self._adult_seen_in_episode = True

        if not sample.is_crying:
            if (
                self._last_cry_ts is not None
                and sample.timestamp - self._last_cry_ts > self.gap_seconds
            ):
                self._reset_episode()
            return None

        # Crying window
        if self._episode_start is None:
            self._episode_start = sample.timestamp
            self._accumulated = 0.0
            self._adult_seen_in_episode = adult_present
            self._event_fired = False

        if self._last_cry_ts is not None:
            self._accumulated += sample.timestamp - self._last_cry_ts
        self._last_cry_ts = sample.timestamp

        if (
            not self._event_fired
            and not self._adult_seen_in_episode
            and self._accumulated >= self.threshold_seconds
        ):
            self._event_fired = True
            return UnattendedCryingEvent(
                timestamp=sample.timestamp,
                accumulated_seconds=self._accumulated,
                adult_present=False,
            )
        return None

    def _reset_episode(self) -> None:
        self._episode_start = None
        self._last_cry_ts = None
        self._accumulated = 0.0
        self._adult_seen_in_episode = False
        self._event_fired = False
