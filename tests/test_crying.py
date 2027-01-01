from __future__ import annotations

import time

import numpy as np
import pytest

from nannycam.audio import CryAccumulator, CryClassifier, CryListener, CryModelError
from nannycam.audio.cry_classifier import DEFAULT_MODEL_PATH, WINDOW_SAMPLES
from nannycam.types import CrySample


def feed(acc, pattern, start=0.0, adult=False):
    events = []
    for i, crying in enumerate(pattern):
        event = acc.update(CrySample(start + i, bool(crying), 0.9 if crying else 0.0), adult)
        if event:
            events.append(event)
    return events


def test_bursts_add_up_but_pauses_do_not():
    burst = [1] * 5 + [0] * 5
    assert not feed(CryAccumulator(10, 30), burst * 5)
    assert len(feed(CryAccumulator(10, 30), burst * 8)) == 1


def test_a_long_quiet_ends_the_episode():
    acc = CryAccumulator(10, 30)
    assert not feed(acc, [1] * 25 + [0] * 12 + [1] * 25)


def test_an_adult_restarts_the_count_and_leaving_does_not_cancel_it():
    acc = CryAccumulator(10, 30)
    assert not feed(acc, [1] * 25)
    assert not feed(acc, [1] * 60, start=25, adult=True)
    assert len(feed(acc, [1] * 40, start=85)) == 1


def test_one_alert_per_cooldown():
    assert len(feed(CryAccumulator(10, 30, cooldown_seconds=600), [1] * 900)) == 2


def test_a_missing_model_is_an_error_not_silence(tmp_path):
    with pytest.raises(CryModelError):
        CryClassifier(tmp_path / "none.tflite").classify(np.zeros(WINDOW_SAMPLES), 0)


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="run: nannycam fetch-models")
def test_the_real_model_runs_and_ignores_noise_and_tones():
    model = CryClassifier().load()
    t = np.arange(WINDOW_SAMPLES) / 16_000
    for sound in (np.zeros_like(t), np.random.default_rng(0).normal(0, 0.1, len(t)),
                  0.4 * np.sin(2 * np.pi * 440 * t)):
        assert not model.classify(sound, 0).is_crying


class FakeModel:
    def load(self):
        return self

    def classify(self, _, timestamp):
        return CrySample(timestamp, True, 0.8)


def wait(condition):
    deadline = time.monotonic() + 3
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


def test_the_listener_reopens_a_lost_stream():
    opened = []

    def windows():
        opened.append(1)
        yield np.ones(WINDOW_SAMPLES)
        raise RuntimeError("rtsp://u:pw@cam went away")

    listener = CryListener(FakeModel(), windows, retry_seconds=0.02).start()
    assert wait(lambda: len(opened) >= 3)
    listener.stop()
    assert listener.drain() and "pw" not in listener.last_error


def test_a_muted_microphone_is_a_fault():
    now = [0.0]
    listener = CryListener(FakeModel(), lambda: iter(()), clock=lambda: now[0])
    for second in range(70):
        now[0] = float(second)
        listener._score(np.zeros(WINDOW_SAMPLES))
    assert listener.failing_for > 60 and "silence" in listener.last_error


def test_sound_is_never_written_anywhere(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    listener = CryListener(FakeModel(), lambda: iter([np.ones(WINDOW_SAMPLES)] * 3)).start()
    assert wait(lambda: listener.samples.qsize() == 3)
    listener.stop()
    assert list(tmp_path.iterdir()) == []
    assert all(isinstance(s, CrySample) for s in listener.drain())
