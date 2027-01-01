"""Camera health — what stops UNKNOWN from becoming a quieter kind of silence.

``UNKNOWN`` was introduced so the system could decline to answer instead of
guessing. On its own that only relocates the failure: a camera degraded for
forty minutes produces no isolation alerts, and from the parent's side forty
minutes of "we cannot see" is indistinguishable from forty minutes of "nothing
happened". The state is honest and the product is not.

So ``UNKNOWN`` carries its own timer and its own surface. A camera that cannot
be read reaches the customer as a camera problem - a different message, a
different urgency, and explicitly not a child-safety alert. Nobody is told their
child may be alone; they are told the camera needs attention.

Three events, and the second matters more than it looks:

``UNREADABLE``
    Continuous unreadability past the threshold. Fires once per episode.
``RECOVERED``
    The camera is readable again. Without this, a customer who fixed the problem
    has no confirmation and a customer who ignored it cannot tell whether it
    resolved itself. An alert with no closing bracket trains people to ignore it.
``DUTY_CYCLE``
    Too much unreadable time across a rolling day, even if no single episode was
    long enough to fire. This is what catches a badly-placed camera: one that
    works most of the time and fails every afternoon when the sun crosses it
    never trips the continuous timer, and would otherwise stay silently
    unreliable.

Duty cycle is accumulated into hourly buckets rather than per-sample. At 5 fps a
rolling day is 432,000 samples; twenty-four buckets answer the same question.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

HOUR_SECONDS = 3600.0

# A gap longer than this is a stream outage rather than a slow frame. It counts
# as unreadable time - a camera we cannot reach is a camera problem, and is
# exactly the condition a customer needs told - but it is never credited as
# readable, which a naive dt would do the moment the stream came back.
MAX_SAMPLE_GAP_SECONDS = 5.0


class HealthEventKind(Enum):
    UNREADABLE = "unreadable"
    RECOVERED = "recovered"
    DUTY_CYCLE = "duty_cycle"


@dataclass(frozen=True)
class CameraHealthAlert:
    """A camera problem, deliberately distinct from a child-safety alert."""

    kind: HealthEventKind
    timestamp: float
    message: str
    source_label: str = "camera"
    duration_seconds: float = 0.0
    duty_cycle: float = 0.0
    reasons: tuple[str, ...] = field(default_factory=tuple)


def format_health_message(
    kind: HealthEventKind, duration_seconds: float, duty_cycle: float, source_label: str
) -> str:
    """Wording that names the camera as the problem, never the child."""
    if kind is HealthEventKind.UNREADABLE:
        minutes = duration_seconds / 60.0
        span = f"{duration_seconds:.0f}s" if duration_seconds < 90 else f"{minutes:.0f} min"
        return (
            f"{source_label}: cannot read the scene for {span}. "
            "Monitoring is paused until the view is clear."
        )
    if kind is HealthEventKind.RECOVERED:
        return f"{source_label}: view is clear again, monitoring resumed."
    return (
        f"{source_label}: unreadable for {duty_cycle:.0%} of the last day. "
        "The camera may need repositioning or cleaning."
    )


class CameraHealthMonitor:
    """Turns a stream of scene verdicts into camera-health events.

    Args:
        unreadable_seconds: Continuous unreadable time before telling the
            customer. Long enough that a passing truck's headlights do not
            notify; short enough that a real outage is not sat on.
        duty_cycle_threshold: Fraction of a rolling day unreadable before the
            installation is flagged.
        duty_window_seconds: Length of the rolling window.
        duty_cycle_cooldown: Minimum gap between duty-cycle notifications. A
            camera sitting above the threshold would otherwise re-notify on
            every sample, which is how customers learn to mute a channel.
        source_label: Feed identifier attached to alerts.
    """

    def __init__(
        self,
        unreadable_seconds: float = 300.0,
        duty_cycle_threshold: float = 0.2,
        duty_window_seconds: float = 86_400.0,
        duty_cycle_cooldown: float = 21_600.0,
        source_label: str = "camera",
    ) -> None:
        self.unreadable_seconds = unreadable_seconds
        self.duty_cycle_threshold = duty_cycle_threshold
        self.duty_window_seconds = duty_window_seconds
        self.duty_cycle_cooldown = duty_cycle_cooldown
        self.source_label = source_label

        self._unhealthy_since: float | None = None
        self._notified_unreadable = False
        self._last_timestamp: float | None = None
        self._last_duty_alert: float | None = None
        # (bucket index, unreadable seconds, total seconds), oldest first.
        self._buckets: deque[list[float]] = deque()

    # -- state -------------------------------------------------------------

    @property
    def unreadable_for(self) -> float:
        """Seconds of continuous unreadability, or 0.0 when healthy."""
        if self._unhealthy_since is None or self._last_timestamp is None:
            return 0.0
        return self._last_timestamp - self._unhealthy_since

    @property
    def duty_cycle(self) -> float:
        """Fraction of the rolling window spent unreadable."""
        total = sum(b[2] for b in self._buckets)
        if total <= 0:
            return 0.0
        return sum(b[1] for b in self._buckets) / total

    def update(
        self, timestamp: float, healthy: bool, reasons: tuple[str, ...] = ()
    ) -> list[CameraHealthAlert]:
        """Ingest one scene verdict and return any newly triggered alerts."""
        alerts: list[CameraHealthAlert] = []

        dt = 0.0 if self._last_timestamp is None else max(0.0, timestamp - self._last_timestamp)
        outage = dt > MAX_SAMPLE_GAP_SECONDS
        if outage:
            # The stream was gone. Count the gap as unreadable rather than
            # crediting it as healthy, and do not let it silently satisfy the
            # continuous timer either - we know only that we could not see.
            healthy = False
        self._last_timestamp = timestamp

        self._accumulate(timestamp, dt, healthy)

        if healthy:
            if self._notified_unreadable:
                alerts.append(self._alert(HealthEventKind.RECOVERED, timestamp))
            self._unhealthy_since = None
            self._notified_unreadable = False
        else:
            if self._unhealthy_since is None:
                self._unhealthy_since = timestamp
            elapsed = timestamp - self._unhealthy_since
            if not self._notified_unreadable and elapsed >= self.unreadable_seconds:
                self._notified_unreadable = True
                alerts.append(
                    self._alert(
                        HealthEventKind.UNREADABLE, timestamp,
                        duration_seconds=elapsed, reasons=reasons,
                    )
                )

        if self._duty_cycle_due(timestamp):
            self._last_duty_alert = timestamp
            alerts.append(self._alert(HealthEventKind.DUTY_CYCLE, timestamp))

        return alerts

    def report_unreadable(self, timestamp: float, reason: str) -> CameraHealthAlert:
        """Report footage judged unreadable after the fact, without waiting.

        Used when the verifier clears an episode because its frames could not be
        read. Something was discarded, so somebody has to be told.
        """
        return CameraHealthAlert(
            kind=HealthEventKind.UNREADABLE,
            timestamp=timestamp,
            message=(
                f"{self.source_label}: the recent picture could not be read, so an "
                "alone timer was cleared. Please check the camera view."
            ),
            source_label=self.source_label,
            duty_cycle=round(self.duty_cycle, 4),
            reasons=(reason,),
        )

    def reset(self) -> None:
        self._unhealthy_since = None
        self._notified_unreadable = False
        self._last_timestamp = None
        self._last_duty_alert = None
        self._buckets.clear()

    # -- internals ---------------------------------------------------------

    def _accumulate(self, timestamp: float, dt: float, healthy: bool) -> None:
        if dt <= 0:
            return
        index = int(timestamp // HOUR_SECONDS)
        if not self._buckets or self._buckets[-1][0] != index:
            self._buckets.append([index, 0.0, 0.0])
        bucket = self._buckets[-1]
        bucket[2] += dt
        if not healthy:
            bucket[1] += dt

        horizon = index - self.duty_window_seconds / HOUR_SECONDS
        while self._buckets and self._buckets[0][0] < horizon:
            self._buckets.popleft()

    def _duty_cycle_due(self, timestamp: float) -> bool:
        # Needs a meaningful slice of the window before it can mean anything: a
        # camera five minutes old is trivially 100% of its own history.
        observed = sum(b[2] for b in self._buckets)
        if observed < self.duty_window_seconds * 0.5:
            return False
        if self.duty_cycle < self.duty_cycle_threshold:
            return False
        if self._last_duty_alert is not None:
            if timestamp - self._last_duty_alert < self.duty_cycle_cooldown:
                return False
        return True

    def _alert(
        self,
        kind: HealthEventKind,
        timestamp: float,
        duration_seconds: float = 0.0,
        reasons: tuple[str, ...] = (),
    ) -> CameraHealthAlert:
        duty = self.duty_cycle
        return CameraHealthAlert(
            kind=kind,
            timestamp=timestamp,
            message=format_health_message(kind, duration_seconds, duty, self.source_label),
            source_label=self.source_label,
            duration_seconds=round(duration_seconds, 2),
            duty_cycle=round(duty, 4),
            reasons=reasons,
        )
