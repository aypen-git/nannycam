"""Camera health: does UNKNOWN reach the customer, and as the right thing?

The component exists because UNKNOWN on its own only relocates silence. So the
tests care that an unreadable camera actually produces a message, that the
message is about the camera rather than the child, and that the channel does not
become noisy enough to be muted - because a muted health channel restores
exactly the silence this was built to remove.
"""

from __future__ import annotations

import pytest

from nannycam.isolation.health import (
    CameraHealthMonitor,
    HealthEventKind,
)

FPS = 5.0
DT = 1.0 / FPS


def run(monitor, seconds, healthy, start=0.0, reasons=()):
    """Feed a steady stretch of verdicts; return every alert raised."""
    alerts = []
    for i in range(1, int(seconds * FPS) + 1):
        alerts += monitor.update(start + i * DT, healthy, reasons)
    return alerts


class TestUnreadable:
    def test_a_healthy_camera_says_nothing(self):
        assert run(CameraHealthMonitor(), 600, True) == []

    def test_brief_unreadability_does_not_notify(self):
        """Headlights across a lens should not page anyone."""
        m = CameraHealthMonitor(unreadable_seconds=300)
        assert run(m, 60, False) == []

    def test_sustained_unreadability_notifies(self):
        m = CameraHealthMonitor(unreadable_seconds=300)
        alerts = run(m, 400, False)
        assert [a.kind for a in alerts] == [HealthEventKind.UNREADABLE]
        assert alerts[0].duration_seconds >= 300

    def test_it_notifies_once_per_episode(self):
        m = CameraHealthMonitor(unreadable_seconds=300)
        alerts = run(m, 1800, False)
        assert sum(a.kind is HealthEventKind.UNREADABLE for a in alerts) == 1

    def test_the_timer_resets_on_recovery(self):
        m = CameraHealthMonitor(unreadable_seconds=300)
        run(m, 200, False)
        run(m, 60, True, start=200)
        assert run(m, 200, False, start=260) == []

    def test_reasons_are_carried_through(self):
        m = CameraHealthMonitor(unreadable_seconds=60)
        alerts = run(m, 120, False, reasons=("contrast 0.04 below 0.100",))
        assert alerts[0].reasons == ("contrast 0.04 below 0.100",)


class TestRecovery:
    def test_recovery_is_announced(self):
        """An alert with no closing bracket trains people to ignore it."""
        m = CameraHealthMonitor(unreadable_seconds=300)
        run(m, 400, False)
        alerts = run(m, 10, True, start=400)
        assert [a.kind for a in alerts] == [HealthEventKind.RECOVERED]

    def test_recovery_is_silent_if_nothing_was_announced(self):
        m = CameraHealthMonitor(unreadable_seconds=300)
        run(m, 60, False)
        assert run(m, 10, True, start=60) == []

    def test_recovery_fires_once(self):
        m = CameraHealthMonitor(unreadable_seconds=300)
        run(m, 400, False)
        alerts = run(m, 600, True, start=400)
        assert sum(a.kind is HealthEventKind.RECOVERED for a in alerts) == 1

    def test_a_second_episode_notifies_again(self):
        m = CameraHealthMonitor(unreadable_seconds=300)
        run(m, 400, False)
        run(m, 60, True, start=400)
        alerts = run(m, 400, False, start=460)
        assert sum(a.kind is HealthEventKind.UNREADABLE for a in alerts) == 1


class TestDutyCycle:
    """Scaled-down window, realistic sample spacing.

    Two ways these tests can pass for the wrong reason, both hit while writing
    them. Samples spaced further apart than MAX_SAMPLE_GAP_SECONDS are correctly
    read as a stream outage, which forces every sample unhealthy. And the alert
    fires the moment the window holds enough evidence, so a feed helper that
    discards return values loses it and the cooldown then hides it.
    """

    WINDOW = 3600.0
    STEP = 2.0

    def _feed(self, monitor, seconds, bad_fraction, start=0.0):
        """Alternate readable and unreadable in ten-minute blocks.

        Returns every alert raised along the way, because that is when they
        happen.
        """
        block, alerts, t = 600.0, [], start
        while t < start + seconds:
            phase = ((t - start) % block) / block
            alerts += monitor.update(t, phase >= bad_fraction)
            t += self.STEP
        return alerts

    def _monitor(self, **kwargs):
        return CameraHealthMonitor(
            unreadable_seconds=1e9,
            duty_cycle_threshold=0.2,
            duty_window_seconds=self.WINDOW,
            **kwargs,
        )

    def test_a_reliable_camera_is_not_flagged(self):
        m = self._monitor()
        alerts = self._feed(m, 7200, bad_fraction=0.05)
        assert m.duty_cycle < 0.2
        assert not any(a.kind is HealthEventKind.DUTY_CYCLE for a in alerts)

    def test_an_intermittently_blind_camera_is_flagged(self):
        """The case a continuous timer misses entirely: fails for part of every
        block, works the rest, never trips a single long episode."""
        m = self._monitor()
        alerts = self._feed(m, 7200, bad_fraction=0.4)
        duty = [a for a in alerts if a.kind is HealthEventKind.DUTY_CYCLE]
        assert duty, "an intermittently blind camera must be surfaced"
        assert duty[0].duty_cycle > 0.2

    def test_a_new_camera_is_not_judged_on_five_minutes(self):
        """Trivially 100% of its own short history; that is not evidence."""
        m = self._monitor()
        alerts, t = [], 0.0
        while t < 300:
            alerts += m.update(t, False)
            t += self.STEP
        assert not any(a.kind is HealthEventKind.DUTY_CYCLE for a in alerts)

    def test_duty_cycle_does_not_re_notify_constantly(self):
        """A muted health channel restores the silence this exists to remove."""
        m = self._monitor(duty_cycle_cooldown=21_600)
        alerts = self._feed(m, 14_400, bad_fraction=0.4)
        assert sum(a.kind is HealthEventKind.DUTY_CYCLE for a in alerts) == 1

    def test_the_cooldown_eventually_expires(self):
        """Persistent neglect should be raised again, just not constantly."""
        m = self._monitor(duty_cycle_cooldown=1800)
        alerts = self._feed(m, 14_400, bad_fraction=0.4)
        assert sum(a.kind is HealthEventKind.DUTY_CYCLE for a in alerts) > 1


class TestStreamOutage:
    def test_a_gap_counts_as_unreadable_not_healthy(self):
        """A camera we cannot reach is a camera problem, not a clean bill."""
        m = CameraHealthMonitor(unreadable_seconds=300)
        m.update(0.0, True)
        m.update(600.0, True)
        assert m.duty_cycle == pytest.approx(1.0)

    def test_a_gap_does_not_silently_satisfy_the_timer(self):
        """We know only that we could not see, not that it was continuous."""
        m = CameraHealthMonitor(unreadable_seconds=300)
        m.update(0.0, True)
        assert m.update(600.0, True) == []

    def test_normal_jitter_is_not_an_outage(self):
        m = CameraHealthMonitor()
        m.update(0.0, True)
        m.update(1.5, True)
        assert m.duty_cycle == pytest.approx(0.0)


class TestMessaging:
    def test_unreadable_message_blames_the_camera(self):
        m = CameraHealthMonitor(unreadable_seconds=300, source_label="nursery")
        message = run(m, 400, False)[0].message.lower()
        assert "nursery" in message
        assert "camera" in message or "scene" in message
        for word in ("child", "baby", "alone", "unattended"):
            assert word not in message, f"health alert must not mention {word!r}"

    def test_recovery_message_is_reassuring(self):
        m = CameraHealthMonitor(unreadable_seconds=300)
        run(m, 400, False)
        assert "clear again" in run(m, 10, True, start=400)[0].message

    def test_duty_cycle_message_suggests_an_action(self):
        m = CameraHealthMonitor(
            unreadable_seconds=1e9, duty_cycle_threshold=0.2, duty_window_seconds=3600.0
        )
        alerts, t = [], 0.0
        while t < 7200:
            alerts += m.update(t, (t % 600) / 600 >= 0.4)
            t += 2.0
        duty = [a for a in alerts if a.kind is HealthEventKind.DUTY_CYCLE]
        assert duty
        assert "repositioning" in duty[0].message or "cleaning" in duty[0].message


class TestState:
    def test_unreadable_for_tracks_the_current_episode(self):
        m = CameraHealthMonitor()
        run(m, 100, False)
        assert m.unreadable_for == pytest.approx(99.8, abs=0.5)

    def test_unreadable_for_is_zero_when_healthy(self):
        m = CameraHealthMonitor()
        run(m, 100, False)
        run(m, 10, True, start=100)
        assert m.unreadable_for == 0.0

    def test_reset_clears_everything(self):
        m = CameraHealthMonitor()
        run(m, 400, False)
        m.reset()
        assert m.unreadable_for == 0.0
        assert m.duty_cycle == 0.0
