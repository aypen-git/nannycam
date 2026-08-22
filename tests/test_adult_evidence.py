"""Adult-state estimator: does noisy detection produce a stable belief?

These tests encode the safety argument, not just the arithmetic. The estimator
exists because the shipped logic let one frame decide a five-minute question, so
the cases that matter are the adversarial ones: isolated spikes, sustained
dropouts, and the moment a degraded camera recovers.
"""

from __future__ import annotations

import pytest

from nannycam.isolation.evidence import (
    EVIDENCE_THRESHOLD,
    AdultState,
    AdultStateEstimator,
    EvidenceSample,
)

FPS = 5.0
DT = 1.0 / FPS


def feed(estimator, pattern, start=0.0, healthy=True, child=True):
    """Push a sequence of per-frame evidence values and return the final state."""
    state = estimator.state
    for i, value in enumerate(pattern):
        state = estimator.update(
            EvidenceSample(
                timestamp=start + i * DT,
                adult_evidence=value,
                child_present=child,
                scene_healthy=healthy,
            )
        )
    return state


def steady(value, seconds):
    return [value] * int(seconds * FPS)


class TestStartup:
    def test_starts_unknown(self):
        assert AdultStateEstimator().state is AdultState.UNKNOWN

    def test_single_sample_cannot_decide(self):
        est = AdultStateEstimator()
        assert feed(est, [1.0]) is AdultState.UNKNOWN

    def test_thin_window_holds_unknown(self):
        """Two seconds of a ten-second window is not a basis for a claim."""
        est = AdultStateEstimator()
        assert feed(est, steady(1.0, 2.0)) is AdultState.UNKNOWN


class TestEnteringPresent:
    def test_sustained_adult_becomes_present(self):
        est = AdultStateEstimator()
        assert feed(est, steady(0.9, 12.0)) is AdultState.PRESENT

    def test_realistic_recall_still_registers(self):
        """70% recall is what the detector actually achieves; it must suffice.

        Requiring consecutive detections would make a returning adult
        unregisterable in practice, which is why the window is a fraction.
        """
        est = AdultStateEstimator()
        pattern = [0.9 if i % 10 < 7 else 0.0 for i in range(int(12.0 * FPS))]
        assert feed(est, pattern) is AdultState.PRESENT

    def test_isolated_spike_does_not_reset_absence(self):
        """The original bug, stated as a test.

        A single adult-shaped frame in an otherwise empty room must not flip the
        belief - that flip is what silently suppressed genuine alerts.
        """
        est = AdultStateEstimator()
        feed(est, steady(0.0, 25.0))
        assert est.state is AdultState.ABSENT

        spike = [0.0] * 10
        spike[5] = 0.99
        assert feed(est, spike, start=25.0) is AdultState.ABSENT

    def test_brief_burst_below_threshold_does_not_flip(self):
        """Even a full second of adult evidence is under half a ten-second window."""
        est = AdultStateEstimator()
        feed(est, steady(0.0, 25.0))
        assert feed(est, steady(0.95, 1.0), start=25.0) is AdultState.ABSENT


class TestEnteringAbsent:
    def test_sustained_emptiness_becomes_absent(self):
        est = AdultStateEstimator()
        assert feed(est, steady(0.0, 25.0)) is AdultState.ABSENT

    def test_adult_leaving_is_recognised(self):
        est = AdultStateEstimator()
        feed(est, steady(0.9, 12.0))
        assert est.state is AdultState.PRESENT
        assert feed(est, steady(0.0, 25.0), start=12.0) is AdultState.ABSENT

    def test_occasional_detection_holds_present(self):
        """10% stray evidence exceeds what the exit condition tolerates."""
        est = AdultStateEstimator()
        feed(est, steady(0.9, 12.0))
        pattern = [0.9 if i % 5 == 0 else 0.0 for i in range(int(25.0 * FPS))]
        assert feed(est, pattern, start=12.0) is AdultState.PRESENT


class TestHysteresisBand:
    def test_mid_band_holds_previous_state(self):
        """30% evidence decides nothing; whichever state we were in persists."""
        pattern = [0.9 if i % 10 < 3 else 0.0 for i in range(int(25.0 * FPS))]

        from_present = AdultStateEstimator()
        feed(from_present, steady(0.9, 12.0))
        assert feed(from_present, pattern, start=12.0) is AdultState.PRESENT

        from_absent = AdultStateEstimator()
        feed(from_absent, steady(0.0, 25.0))
        assert feed(from_absent, pattern, start=25.0) is AdultState.ABSENT

    def test_no_band_is_rejected(self):
        with pytest.raises(ValueError, match="no hysteresis band"):
            AdultStateEstimator(enter_fraction=0.3, exit_fraction=0.5)

    def test_touching_band_is_rejected(self):
        """enter=0.5, exit=0.5 leaves an overlap at exactly 50%."""
        with pytest.raises(ValueError, match="no hysteresis band"):
            AdultStateEstimator(enter_fraction=0.5, exit_fraction=0.5)

    def test_defaults_have_a_band(self):
        est = AdultStateEstimator()
        assert (1 - est.exit_fraction) < est.enter_fraction


class TestDegradedScene:
    def test_degraded_forces_unknown(self):
        est = AdultStateEstimator()
        feed(est, steady(0.0, 25.0))
        assert est.state is AdultState.ABSENT
        assert feed(est, [0.0], start=25.0, healthy=False) is AdultState.UNKNOWN

    def test_degraded_samples_are_not_counted_as_absence(self):
        """A camera that cannot see must not manufacture an isolation claim."""
        est = AdultStateEstimator()
        feed(est, steady(0.0, 30.0), healthy=False)
        assert est.state is AdultState.UNKNOWN

    def test_recovery_requires_refilling_the_window(self):
        est = AdultStateEstimator()
        feed(est, steady(0.0, 30.0), healthy=False)
        assert feed(est, steady(0.0, 2.0), start=30.0) is AdultState.UNKNOWN
        assert feed(est, steady(0.0, 25.0), start=32.0) is AdultState.ABSENT

    def test_stale_samples_do_not_survive_a_long_outage(self):
        """Belief from before a ten-minute blackout is not belief about now."""
        est = AdultStateEstimator()
        feed(est, steady(0.9, 12.0))
        assert est.state is AdultState.PRESENT
        feed(est, [0.0], start=612.0, healthy=False)
        assert est.state is AdultState.UNKNOWN
        assert feed(est, steady(0.9, 2.0), start=613.0) is AdultState.UNKNOWN


class TestThresholdBoundary:
    def test_evidence_exactly_at_threshold_counts(self):
        est = AdultStateEstimator()
        assert feed(est, steady(EVIDENCE_THRESHOLD, 12.0)) is AdultState.PRESENT

    def test_evidence_just_below_threshold_does_not(self):
        est = AdultStateEstimator()
        assert feed(est, steady(EVIDENCE_THRESHOLD - 0.01, 25.0)) is AdultState.ABSENT


class TestReset:
    def test_reset_returns_to_unknown(self):
        est = AdultStateEstimator()
        feed(est, steady(0.9, 12.0))
        est.reset()
        assert est.state is AdultState.UNKNOWN
        assert feed(est, [0.9], start=100.0) is AdultState.UNKNOWN
