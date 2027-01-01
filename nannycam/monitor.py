"""The monitoring process: one camera, watched until told to stop.

This runs on its own. The dashboard reads from it and no browser has to be open.

The rule here is that **every way of not monitoring is itself an alert**. The camera
going away, the picture freezing, the detector failing, the machine being too slow,
the microphone dying and the program stopping each send a message, because all of
them look the same as "nothing happened" to somebody who is only waiting for a
notification.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import requests

from nannycam.alerts import AlertDispatcher
from nannycam.audio import CryAccumulator, CryListener
from nannycam.config import PipelineConfig
from nannycam.isolation.evidence import AdultState
from nannycam.isolation.factory import build_pipeline
from nannycam.isolation.health import HealthEventKind
from nannycam.isolation.ladder import AlertConfidence, IsolationAlert
from nannycam.render import annotate, encode_jpeg
from nannycam.store import AlertStore
from nannycam.types import Frame, PipelineEvent, SeverityTier

logger = logging.getLogger(__name__)

FAULT_GRACE_SECONDS = 30.0      # a detector or sound fault must last this long
REMIND_SECONDS = 6 * 3600.0     # repeat an unresolved fault this often
SPEED_WINDOW_SECONDS = 60.0
MIN_FPS = 1.0                   # below this the evidence windows are too thin
HUNG_SECONDS = 120.0
EXIT_HUNG = 75

CAVEAT = "This is an automatic check and it can be wrong. Please look for yourself."


def describe_duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} seconds"
    minutes = round(seconds / 60)
    return f"{minutes} minute" + ("s" if minutes != 1 else "")


def isolation_text(alert: IsolationAlert, camera: str) -> str:
    still = "still " if alert.tier >= 2 else ""
    second_look = (
        "A second look at the footage found no adult either."
        if alert.confidence is AlertConfidence.VERIFIED
        else "A second look at the footage could not confirm this."
    )
    return (
        f"{camera}: a child {still}appears to be alone, for about "
        f"{describe_duration(alert.credit_seconds)}. {second_look} {CAVEAT}"
    )


class Fault:
    """One thing that can go wrong: says so once, reminds, and says when it clears."""

    def __init__(self, broken: str, fixed: str) -> None:
        self.broken, self.fixed = broken, fixed
        self.active = False
        self._told_at = 0.0

    def update(self, failing: bool, now: float) -> str | None:
        """``"broken"``, ``"fixed"`` or ``None`` when there is nothing to say."""
        if failing:
            if not self.active or now - self._told_at >= REMIND_SECONDS:
                self.active, self._told_at = True, now
                return "broken"
        elif self.active:
            self.active = False
            return "fixed"
        return None


class Monitor:
    """Tie a camera, the decision path, crying and alerts together.

    Args:
        source: Started :class:`~nannycam.capture.LiveSource` or look-alike.
        detector / verifier_detector: Separate instances; they run on two threads.
        listener: Optional, already started.
    """

    def __init__(
        self,
        config: PipelineConfig,
        source,
        detector,
        dispatcher: AlertDispatcher,
        store: AlertStore,
        verifier_detector=None,
        listener: CryListener | None = None,
        clock=time.monotonic,
        demo: bool = False,
    ) -> None:
        self.config = config
        self.source = source
        self.dispatcher = dispatcher
        self.store = store
        self.listener = listener
        self.demo = demo
        self.camera = config.camera_name
        self.pipeline = build_pipeline(config, detector, verifier_detector, live=True)
        self.crying = CryAccumulator(
            gap_seconds=config.cry_gap_seconds,
            threshold_seconds=config.cry_accumulation_threshold_seconds,
        )
        self.snapshot_dir = Path(config.data_dir) / "snapshots"
        self.snapshot_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

        self._clock = clock
        self._last_tick = clock()
        self._next_due = clock()
        self._last_frame: Frame | None = None
        self._last_output = None
        self._announced = False
        self._error = ""
        self._error_since: float | None = None
        self._processed: deque[float] = deque()
        self._speed_from = clock()
        self._purged_at = -float("inf")

        name = self.camera
        self.faults = {
            "camera": Fault(
                f"{name}: camera offline. Nothing is being monitored.",
                f"{name}: camera is back. Monitoring has resumed.",
            ),
            "detector": Fault(
                f"{name}: the picture cannot be analysed. Nothing is being monitored.",
                f"{name}: picture analysis works again. Monitoring has resumed.",
            ),
            "speed": Fault(
                f"{name}: this computer is too slow to monitor reliably. Alerts may be "
                "late or missing.",
                f"{name}: monitoring speed is back to normal.",
            ),
            "sound": Fault(
                f"{name}: no sound is reaching the crying detector, so crying will not "
                "be noticed.",
                f"{name}: sound is back. Listening for crying again.",
            ),
        }

    # -- loop --------------------------------------------------------------

    def run(self, stop: threading.Event) -> None:
        """Watch until ``stop`` is set. Individual failures never end the loop."""
        threading.Thread(target=self._watchdog, args=(stop,), daemon=True).start()
        if self.config.heartbeat_url:
            threading.Thread(target=self._heartbeat, args=(stop,), daemon=True).start()
        try:
            while not stop.is_set():
                try:
                    self.step()
                except Exception:  # noqa: BLE001 - staying alive is the job
                    logger.exception("Unexpected error; monitoring continues")
                    stop.wait(1)
        finally:
            self.pipeline.close()
            self._say("system", f"{self.camera}: monitoring has stopped.")

    def step(self) -> None:
        """Wait briefly for a frame, process it if one came, check every fault."""
        interval = 1.0 / self.config.detect_fps
        wait = self._next_due - self._clock()
        if wait > 0:
            time.sleep(min(wait, interval))
        frame = self.source.read(timeout=0.5)
        now = self._clock()
        self._last_tick = now
        self._next_due = max(self._next_due + interval, now)
        if frame is not None:
            self._process(frame, now)
        elif self.source.seconds_since_frame > 10:
            # Waiting for a lost camera is not this computer being slow.
            self._processed.clear()
            self._speed_from = now
        self._check_sound(now)
        self._check_faults(now)
        if now - self._purged_at > 86_400:
            self._purged_at = now
            self.store.purge(self.config.retention_days)

    def _process(self, frame: Frame, now: float) -> None:
        try:
            out = self.pipeline.process(frame)
        except Exception as exc:  # noqa: BLE001 - reported below as a fault
            if self._error_since is None:
                self._error_since = now
                logger.exception("Frame could not be analysed")
            self._error = type(exc).__name__
            return
        self._error_since, self._error = None, ""
        self._last_frame, self._last_output = frame, out
        self._processed.append(now)

        if not self._announced:
            self._announced = True
            self._say("system", f"{self.camera}: monitoring has started.")
        for alert in out.alerts:
            self._raise(
                "isolation", isolation_text(alert, self.camera),
                SeverityTier.TIER_2 if alert.tier >= 2 else SeverityTier.TIER_1,
                picture=True, ask=True,
                credit_seconds=alert.credit_seconds, confidence=alert.confidence.value,
            )
        for alert in out.health_alerts:
            self._raise(
                "camera", alert.message, SeverityTier.TIER_1,
                picture=alert.kind is HealthEventKind.UNREADABLE, reasons=list(alert.reasons),
            )

    # -- checks ------------------------------------------------------------

    def _check_sound(self, now: float) -> None:
        if self.listener is None:
            return
        state = self._adult_state(now)
        for sample in self.listener.drain():
            event = self.crying.update(
                sample,
                adult_present=state is AdultState.PRESENT,
                adult_known_absent=state is AdultState.ABSENT,
            )
            if event is None:
                continue
            seen = (
                "and no adult is in view"
                if event.adult_known_absent
                else "and the camera cannot tell whether an adult is there"
            )
            self._raise(
                "crying",
                f"{self.camera}: crying for about "
                f"{describe_duration(event.accumulated_seconds)}, {seen}. {CAVEAT}",
                SeverityTier.TIER_1, picture=True, ask=True,
                cry_seconds=round(event.accumulated_seconds, 1),
            )

    def _adult_state(self, now: float) -> AdultState:
        """The last belief, but only while there is a recent picture behind it."""
        if self._last_output is None or self.source.seconds_since_frame > 5:
            return AdultState.UNKNOWN
        return self._last_output.adult_state

    def _check_faults(self, now: float) -> None:
        offline = self.source.seconds_since_frame > self.config.camera_offline_seconds
        failing = {
            "camera": offline,
            "detector": self._error_since is not None
            and now - self._error_since > FAULT_GRACE_SECONDS,
            "speed": self._too_slow(now) and not offline and self._error_since is None,
            "sound": self.listener is not None
            and self.listener.failing_for > self.config.camera_offline_seconds,
        }
        detail = {
            "camera": getattr(self.source, "last_error", ""),
            "detector": self._error,
            "sound": self.listener.last_error if self.listener else "",
        }
        for name, fault in self.faults.items():
            change = fault.update(failing[name], now)
            if change == "broken":
                reason = f" Reason: {detail[name]}." if detail.get(name) else ""
                self._say("camera" if name == "camera" else "system", fault.broken + reason)
            elif change == "fixed":
                self._say("camera" if name == "camera" else "system", fault.fixed)

    def _too_slow(self, now: float) -> bool:
        while self._processed and self._processed[0] < now - SPEED_WINDOW_SECONDS:
            self._processed.popleft()
        if not self._announced or now - self._speed_from < SPEED_WINDOW_SECONDS:
            return False
        return self.fps(now) < min(MIN_FPS, self.config.detect_fps * 0.5)

    def fps(self, now: float | None = None) -> float:
        now = self._clock() if now is None else now
        span = min(SPEED_WINDOW_SECONDS, max(1.0, now - self._speed_from))
        return len([t for t in list(self._processed) if t >= now - span]) / span

    # -- alerts ------------------------------------------------------------

    def _say(self, source: str, message: str) -> None:
        self._raise(source, message, SeverityTier.TIER_1)

    def _raise(
        self, source: str, message: str, tier: SeverityTier,
        picture: bool = False, ask: bool = False, **metadata,
    ) -> None:
        """Record and send. Each part may fail without taking the others with it."""
        event = PipelineEvent(
            event_id=uuid.uuid4().hex,
            timestamp=time.time(),
            tier=tier,
            source=source,
            message=message,
            metadata={
                "camera": self.camera,
                "local_time": time.strftime("%a %d %b, %H:%M:%S %Z"),
                "ask_feedback": ask,
                **metadata,
            },
        )
        if picture:
            try:
                event.snapshot_path = self._save_snapshot(event.event_id)
            except Exception:  # noqa: BLE001
                logger.exception("Could not save a snapshot; sending without it")
        logger.warning("ALERT [%s] %s", source, message)
        try:
            self.store.add(event)
        except Exception:  # noqa: BLE001
            logger.exception("Could not record the alert; sending it anyway")
        self.dispatcher.dispatch(event)

    def _save_snapshot(self, event_id: str) -> str | None:
        jpeg = self.picture()
        if jpeg is None:
            return None
        path = self.snapshot_dir / f"{event_id}.jpg"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(jpeg)
        return str(path)

    def picture(self) -> bytes | None:
        """The latest processed frame with its boxes, as JPEG."""
        frame, out = self._last_frame, self._last_output
        if frame is None or out is None:
            return None
        return encode_jpeg(annotate(frame.bgr, out.detections))

    # -- reporting ---------------------------------------------------------

    def alive(self) -> bool:
        return self._clock() - self._last_tick < HUNG_SECONDS / 2

    def status(self) -> dict:
        """What the dashboard shows. Safe to call from any thread."""
        out = self._last_output
        faults = [name for name, fault in self.faults.items() if fault.active]
        frame_age = self.source.seconds_since_frame
        return {
            "camera": self.camera,
            "demo": self.demo,
            "monitoring": self.alive() and out is not None and not faults and frame_age < 10,
            "faults": faults,
            "camera_error": getattr(self.source, "last_error", "") if frame_age > 10 else "",
            "frame_age": round(frame_age, 1),
            "fps": round(self.fps(), 1),
            "child": bool(out and out.child_present),
            "adult": out.adult_state.value if out else "unknown",
            "scene_ok": bool(out and out.scene_healthy),
            "alone_seconds": round(out.credit_seconds) if out else 0,
            "alert_after_seconds": round(self.config.ladder_confirmed_seconds),
            "crying": (
                {
                    "score": round(self.listener.last_score, 2),
                    "seconds": round(self.crying.accumulated_seconds),
                }
                if self.listener else None
            ),
            "channels": {
                name: {"ok": s.healthy, "error": s.last_error if not s.healthy else "",
                       "waiting": s.waiting}
                for name, s in self.dispatcher.status.items()
            },
        }

    # -- helpers on their own threads ----------------------------------------

    def _watchdog(self, stop: threading.Event) -> None:
        """End the process if the loop hangs, so whatever started it can restart it."""
        while not stop.wait(5):
            if self._clock() - self._last_tick > HUNG_SECONDS:
                logger.critical("Monitoring loop is stuck; exiting so it can be restarted")
                self._say("system", f"{self.camera}: monitoring got stuck and is restarting.")
                self.dispatcher.close(timeout=10)
                os._exit(EXIT_HUNG)

    def _heartbeat(self, stop: threading.Event) -> None:
        while not stop.is_set():
            if self.status()["monitoring"]:
                try:
                    requests.get(self.config.heartbeat_url, timeout=10)
                except requests.RequestException as exc:
                    logger.warning("Heartbeat failed (%s)", type(exc).__name__)
            stop.wait(60)


def analyze(config: PipelineConfig, frames, detector, name: str) -> dict:
    """Run a recording through the same decision path as the camera.

    Returns the alerts with their time in the recording, plus summary figures.
    """
    alerts, notes, peak, last, count = [], [], 0.0, 0.0, 0
    with build_pipeline(config, detector, source_label=name, live=False) as pipeline:
        for frame in frames:
            out = pipeline.process(frame)
            count, last = count + 1, frame.timestamp
            peak = max(peak, out.credit_seconds)
            for alert in out.alerts:
                alerts.append({
                    "time": frame.timestamp, "tier": alert.tier,
                    "message": isolation_text(alert, name),
                    "jpeg": encode_jpeg(annotate(frame.bgr, out.detections)),
                })
            for alert in out.health_alerts:
                notes.append({"time": frame.timestamp, "message": alert.message})
    return {"alerts": alerts, "camera": notes, "frames": count, "seconds": last,
            "longest_alone": peak}


__all__ = ["Monitor", "analyze"]
