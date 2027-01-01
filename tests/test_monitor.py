"""Every way of not monitoring has to say so."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from nannycam.config import PipelineConfig
from nannycam.isolation.evidence import AdultState
from nannycam.monitor import REMIND_SECONDS, Monitor, analyze
from nannycam.store import AlertStore
from nannycam.types import CrySample, Detection, Frame

IMAGE = np.random.default_rng(0).integers(40, 220, (90, 160, 3), np.uint8)
CHILD = Detection("child", 0.8, 100, 50, 120, 80)
ADULT = Detection("adult", 0.8, 10, 10, 50, 85)


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


class Source:
    last_error = ""

    def __init__(self, clock):
        self.clock, self.online, self.last, self.n = clock, True, clock(), 0

    def read(self, timeout=0):
        if not self.online:
            return None
        self.last, self.n = self.clock(), self.n + 1
        return Frame(self.n, self.clock(), IMAGE)

    @property
    def seconds_since_frame(self):
        return self.clock() - self.last


class Detector:
    result, error = (CHILD,), None

    def detect(self, _):
        if self.error:
            raise self.error
        return list(self.result)


class Outbox:
    status, configured = {}, True

    def __init__(self):
        self.events = []

    def dispatch(self, event):
        self.events.append(event)

    @property
    def texts(self):
        return [e.message for e in self.events]


class Listener:
    failing_for, last_error, last_score = 0.0, "", 0.0

    def __init__(self):
        self.queue = []

    def drain(self):
        out, self.queue = self.queue, []
        return out


class Rig:
    def __init__(self, tmp_path, listener=None, **config):
        settings = dict(data_dir=str(tmp_path), detect_fps=5, camera_name="Nursery",
                        isolation_tier1_minutes=1, isolation_tier2_minutes=2) | config
        self.clock, self.detector, self.out = Clock(), Detector(), Outbox()
        self.source, self.listener = Source(self.clock), listener
        self.store = AlertStore(tmp_path / "a.db")
        self.monitor = Monitor(
            PipelineConfig(_env_file=None, **settings), self.source, self.detector,
            self.out, self.store, listener=listener, clock=self.clock,
        )

    def run(self, seconds, step=0.2):
        for _ in range(int(seconds / step)):
            self.clock.now += step
            self.monitor.step()

    def said(self, text):
        return [t for t in self.out.texts if text in t]


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def test_a_child_alone_alerts_with_a_picture_and_a_button(rig):
    rig.run(80)
    alert = next(e for e in rig.out.events if e.source == "isolation")
    assert "appears to be alone, for about 60 seconds" in alert.message
    assert "can be wrong" in alert.message
    assert alert.metadata["ask_feedback"]
    assert open(alert.snapshot_path, "rb").read(2) == b"\xff\xd8"
    assert rig.store.get(alert.event_id)["message"] == alert.message


def test_it_runs_far_past_the_old_two_minute_limit(rig):
    rig.detector.result = (CHILD, ADULT)
    rig.run(600)
    assert not rig.said("alone")
    rig.detector.result = (CHILD,)
    rig.run(200)
    assert len(rig.said("alone")) == 2       # the alert, then the escalation


def test_camera_offline_and_back(rig):
    rig.run(10)
    rig.source.online = False
    rig.run(55)
    assert not rig.said("offline")
    rig.run(20)
    assert len(rig.said("camera offline")) == 1
    assert not rig.monitor.status()["monitoring"]
    rig.source.online = True
    rig.run(5)
    assert len(rig.said("camera is back")) == 1
    assert rig.monitor.status()["monitoring"]


def test_a_camera_that_never_connects_is_reported(rig):
    rig.source.online = False
    rig.run(70)
    assert rig.said("camera offline") and not rig.said("has started")


def test_an_unresolved_fault_is_repeated(rig):
    rig.source.online = False
    rig.run(REMIND_SECONDS + 200, step=20)
    assert len(rig.said("camera offline")) == 2


def test_a_failing_detector_is_reported_and_survived(rig):
    rig.run(5)
    rig.detector.error = RuntimeError("boom")
    rig.run(40)
    assert len(rig.said("cannot be analysed")) == 1
    rig.detector.error = None
    rig.run(5)
    assert rig.said("works again")


def test_a_computer_that_is_too_slow_is_reported(rig):
    """Past a two-second gap the credit freezes, so slowness would be silence."""
    rig.run(300, step=3)
    assert len(rig.said("too slow")) == 1


def test_a_full_disk_does_not_stop_the_message(rig, monkeypatch):
    def full(*_a, **_k):
        raise OSError("No space left on device")

    monkeypatch.setattr(rig.store, "add", full)
    monkeypatch.setattr(rig.monitor, "_save_snapshot", full)
    rig.run(80)
    assert rig.said("appears to be alone")


def test_the_loop_survives_errors_and_says_goodbye(rig, monkeypatch):
    stop, calls = threading.Event(), []

    def step():
        calls.append(1)
        if len(calls) > 1:
            stop.set()
        raise ValueError("surprise")

    monkeypatch.setattr(rig.monitor, "step", step)
    rig.monitor.run(stop)
    assert len(calls) == 2 and rig.said("monitoring has stopped")


def cry(rig, seconds):
    for _ in range(seconds):
        rig.listener.queue.append(CrySample(rig.clock() + 1, True, 0.9))
        rig.run(1)


def test_crying_alone_alerts_once(tmp_path):
    rig = Rig(tmp_path, Listener(), isolation_tier1_minutes=60, isolation_tier2_minutes=90)
    rig.run(25)
    cry(rig, 90)
    assert len(rig.said("no adult is in view")) == 1


def test_crying_with_an_adult_there_does_not(tmp_path):
    rig = Rig(tmp_path, Listener())
    rig.detector.result = (CHILD, ADULT)
    rig.run(25)
    assert rig.monitor._adult_state(rig.clock()) is AdultState.PRESENT
    cry(rig, 60)
    assert not rig.said("crying")


def test_crying_still_alerts_when_the_camera_is_down(tmp_path):
    rig = Rig(tmp_path, Listener())
    rig.source.online = False
    cry(rig, 40)
    assert rig.said("cannot tell whether an adult is there")


def test_lost_sound_is_reported(tmp_path):
    rig = Rig(tmp_path, Listener())
    rig.listener.failing_for = 90
    rig.run(2)
    assert rig.said("no sound is reaching")


def test_a_recording_uses_the_same_decisions():
    config = PipelineConfig(_env_file=None, isolation_tier1_minutes=1, isolation_tier2_minutes=2)
    frames = (Frame(i, i / 5, IMAGE) for i in range(5 * 90))
    result = analyze(config, frames, Detector(), "clip")
    assert [round(a["time"]) for a in result["alerts"]] == [70]
    assert result["alerts"][0]["jpeg"][:2] == b"\xff\xd8"


def test_hit_and_shake_detection_is_not_connected():
    """It is unvalidated, so nothing the monitor loads may reach it."""
    import subprocess
    import sys

    code = ("import sys, nannycam.monitor, nannycam.cli, nannycam.dashboard;"
            "print([m for m in sys.modules if m.startswith('nannycam.impact')])")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout.strip() == "[]", done.stderr
