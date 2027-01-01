"""Cry detection and unattended-crying episodes.

The classifier is YAMNet, Google's general sound-event model, used as published.
It was trained on AudioSet, where "Baby cry, infant cry" is one of 521 classes, and
is released under the Apache License 2.0. Nothing here is trained on, or stores,
anybody's audio: each window is scored in memory and dropped.
"""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nannycam.types import CrySample

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/audio_classifier/"
    "yamnet/float32/1/yamnet.tflite"
)
MODEL_SHA256 = "4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "yamnet.tflite"

SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 15_600  # 0.975 s, fixed by the model
CRY_LABELS = ("Baby cry, infant cry",)


class CryModelError(RuntimeError):
    """The audio model is missing, altered or cannot be run."""


@dataclass(frozen=True)
class UnattendedCryingEvent:
    """Accumulated crying crossed the threshold with no adult established."""

    timestamp: float
    accumulated_seconds: float
    adult_known_absent: bool


def fetch_model(path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Download the model once and check it is exactly the file expected."""
    import requests

    path = Path(path)
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == MODEL_SHA256:
        return path
    response = requests.get(MODEL_URL, timeout=60)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != MODEL_SHA256:
        raise CryModelError("the downloaded audio model does not match its checksum")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(response.content)
    partial.replace(path)
    return path


class CryClassifier:
    """Score one second of sound for a crying baby.

    Loading fails loudly. The previous version answered "not crying" when it had
    no model, which looks the same as a quiet room.

    Args:
        model_path: YAMNet ``.tflite`` file.
        confidence_threshold: Score at or above which a window counts as crying.
    """

    sample_rate = SAMPLE_RATE
    window_samples = WINDOW_SAMPLES
    window_seconds = WINDOW_SAMPLES / SAMPLE_RATE

    def __init__(
        self, model_path: str | Path | None = None, confidence_threshold: float = 0.3
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.confidence_threshold = confidence_threshold
        self._interpreter = None

    def load(self) -> CryClassifier:
        if not self.model_path.is_file():
            raise CryModelError(
                f"audio model not found at {self.model_path}; run: nannycam fetch-models"
            )
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError as exc:
            raise CryModelError("ai-edge-litert is not installed") from exc
        with zipfile.ZipFile(self.model_path) as bundle:
            labels = bundle.read("yamnet_label_list.txt").decode().splitlines()
        self._classes = [labels.index(name) for name in CRY_LABELS]
        interpreter = Interpreter(model_path=str(self.model_path), num_threads=1)
        interpreter.allocate_tensors()
        self._input = interpreter.get_input_details()[0]
        self._output = interpreter.get_output_details()[0]
        self._interpreter = interpreter
        return self

    def classify(self, audio: np.ndarray, timestamp: float) -> CrySample:
        """Score mono 16 kHz float samples in ``[-1, 1]``."""
        if self._interpreter is None:
            self.load()
        window = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        audio = np.asarray(audio, dtype=np.float32).ravel()[:WINDOW_SAMPLES]
        window[: len(audio)] = audio
        self._interpreter.set_tensor(
            self._input["index"], window.reshape(self._input["shape"])
        )
        self._interpreter.invoke()
        scores = self._interpreter.get_tensor(self._output["index"]).ravel()
        score = float(max(scores[i] for i in self._classes))
        return CrySample(
            timestamp=timestamp,
            is_crying=score >= self.confidence_threshold,
            confidence=score,
        )


class CryAccumulator:
    """Add up crying across an episode and say when nobody has come.

    Babies cry in bursts, so windows separated by less than ``gap_seconds`` are one
    episode. Only crying itself is counted, never the pauses between bursts.

    An adult who is *established* as present restarts the count, because somebody
    is with the child. It restarts rather than cancels: if they leave and the crying
    goes on, the count begins again.

    Args:
        gap_seconds: Quiet for longer than this ends the episode.
        threshold_seconds: Crying needed to raise an event.
        cooldown_seconds: Least time between two events.
    """

    def __init__(
        self,
        gap_seconds: float = 10.0,
        threshold_seconds: float = 30.0,
        cooldown_seconds: float = 600.0,
    ) -> None:
        self.gap_seconds = gap_seconds
        self.threshold_seconds = threshold_seconds
        self.cooldown_seconds = cooldown_seconds
        self._accumulated = 0.0
        self._last_cry: float | None = None
        self._last_event: float | None = None

    @property
    def accumulated_seconds(self) -> float:
        return self._accumulated

    def update(
        self,
        sample: CrySample,
        adult_present: bool,
        window_seconds: float = CryClassifier.window_seconds,
        adult_known_absent: bool = True,
    ) -> UnattendedCryingEvent | None:
        """Add one window. ``adult_known_absent`` False means the camera cannot tell."""
        now = sample.timestamp
        if self._last_cry is not None and now - self._last_cry > self.gap_seconds:
            self._accumulated, self._last_cry = 0.0, None
        if adult_present:
            self._accumulated = 0.0
            if sample.is_crying:
                self._last_cry = now
            return None
        if not sample.is_crying:
            return None

        since = window_seconds if self._last_cry is None else now - self._last_cry
        self._accumulated += min(window_seconds, max(0.0, since))
        self._last_cry = now

        cooling = self._last_event is not None and now - self._last_event < self.cooldown_seconds
        if self._accumulated + 1e-6 < self.threshold_seconds or cooling:
            return None
        self._last_event = now
        event = UnattendedCryingEvent(now, self._accumulated, adult_known_absent)
        self._accumulated = 0.0
        return event
