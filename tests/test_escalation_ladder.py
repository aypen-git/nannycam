"""Escalation ladder: the four verifier outcomes, and the difference between them.

Conflating any two of these outcomes causes a different failure, so each gets
its own test. The one that matters most is INCONCLUSIVE: suppressing there would
turn a verifier fault into silence, which is the failure the whole system exists
to prevent.
"""

from __future__ import annotations

from nannycam.isolation.accumulator import IsolationStage, IsolationStatus, StageEvent
from nannycam.isolation.ladder import (
    MAX_VERIFICATIONS_PER_EPISODE,
    AlertConfidence,
    EscalationLadder,
    VerificationOutcome,
)


def status(credit, *stages, timestamp=100.0):
    return IsolationStatus(
        timestamp=timestamp,
        credit_seconds=credit,
        stage=stages[-1] if stages else IsolationStage.IDLE,
        accruing=True,
        frozen=False,
        events=tuple(
            StageEvent(stage=s, timestamp=timestamp, credit_seconds=credit) for s in stages
        ),
    )


def reach_probable(ladder):
    return ladder.observe(status(60.0, IsolationStage.POSSIBLE, IsolationStage.PROBABLE))


class TestVerificationRequest:
    def test_probable_requests_verification(self):
        out = reach_probable(EscalationLadder())
        assert out.request_verification is True
        assert out.alerts == ()

    def test_possible_alone_does_not(self):
        out = EscalationLadder().observe(status(20.0, IsolationStage.POSSIBLE))
        assert out.request_verification is False
        assert out.alerts == ()

    def test_ladder_knows_it_is_waiting(self):
        ladder = EscalationLadder()
        assert ladder.awaiting_verification is False
        reach_probable(ladder)
        assert ladder.awaiting_verification is True


class TestPass:
    def test_pass_notifies_verified(self):
        ladder = EscalationLadder()
        reach_probable(ladder)
        ladder.record_verification(VerificationOutcome.PASS)
        out = ladder.observe(status(120.0, IsolationStage.CONFIRMED))
        assert len(out.alerts) == 1
        assert out.alerts[0].confidence is AlertConfidence.VERIFIED
        assert out.alerts[0].tier == 1
        assert "unverified" not in out.alerts[0].message


class TestOverturn:
    def test_overturn_suppresses_and_demotes(self):
        ladder = EscalationLadder(demote_to_seconds=15.0)
        reach_probable(ladder)
        out = ladder.record_verification(VerificationOutcome.OVERTURN)
        assert out.alerts == ()
        assert out.near_miss is True
        assert out.credit_override == 15.0

    def test_overturn_does_not_route_to_camera_health(self):
        """An adult was found. The camera is fine; the live path was wrong."""
        ladder = EscalationLadder()
        reach_probable(ladder)
        assert ladder.record_verification(VerificationOutcome.OVERTURN).camera_health is False


class TestInconclusive:
    def test_inconclusive_still_notifies_marked_unverified(self):
        """The load-bearing case: a verifier fault must not become silence."""
        ladder = EscalationLadder()
        reach_probable(ladder)
        ladder.record_verification(VerificationOutcome.INCONCLUSIVE)
        out = ladder.observe(status(120.0, IsolationStage.CONFIRMED))
        assert len(out.alerts) == 1
        assert out.alerts[0].confidence is AlertConfidence.UNVERIFIED
        assert "unverified" in out.alerts[0].message

    def test_verifier_that_never_answers_is_inconclusive(self):
        """Unavailable is inconclusive. CONFIRMED does not wait for a verdict."""
        ladder = EscalationLadder()
        reach_probable(ladder)
        out = ladder.observe(status(120.0, IsolationStage.CONFIRMED))
        assert len(out.alerts) == 1
        assert out.alerts[0].confidence is AlertConfidence.UNVERIFIED
        assert any("did not answer" in n for n in out.notes)

    def test_inconclusive_does_not_clear_credit(self):
        ladder = EscalationLadder()
        reach_probable(ladder)
        out = ladder.record_verification(VerificationOutcome.INCONCLUSIVE)
        assert out.credit_override is None
        assert out.camera_health is False


class TestSceneDegraded:
    def test_degraded_routes_to_camera_health_and_clears(self):
        """Different in kind from inconclusive: the credit rests on unreadable frames."""
        ladder = EscalationLadder()
        reach_probable(ladder)
        out = ladder.record_verification(VerificationOutcome.SCENE_DEGRADED)
        assert out.camera_health is True
        assert out.credit_override == 0.0
        assert out.alerts == ()

    def test_degraded_is_not_silence(self):
        """The customer hears something - just the true thing."""
        ladder = EscalationLadder()
        reach_probable(ladder)
        out = ladder.record_verification(VerificationOutcome.SCENE_DEGRADED)
        assert out.camera_health is True
        assert out.notes

    def test_degraded_and_inconclusive_differ(self):
        a, b = EscalationLadder(), EscalationLadder()
        reach_probable(a)
        reach_probable(b)
        degraded = a.record_verification(VerificationOutcome.SCENE_DEGRADED)
        inconclusive = b.record_verification(VerificationOutcome.INCONCLUSIVE)
        assert degraded.camera_health != inconclusive.camera_health
        assert degraded.credit_override != inconclusive.credit_override


class TestEscalation:
    def test_escalated_notifies_tier_two(self):
        ladder = EscalationLadder()
        reach_probable(ladder)
        ladder.record_verification(VerificationOutcome.PASS)
        ladder.observe(status(120.0, IsolationStage.CONFIRMED))
        out = ladder.observe(status(600.0, IsolationStage.ESCALATED))
        assert len(out.alerts) == 1
        assert out.alerts[0].tier == 2
        assert out.alerts[0].stage is IsolationStage.ESCALATED

    def test_each_rung_notifies_once(self):
        ladder = EscalationLadder()
        reach_probable(ladder)
        ladder.record_verification(VerificationOutcome.PASS)
        first = ladder.observe(status(120.0, IsolationStage.CONFIRMED))
        again = ladder.observe(status(130.0, IsolationStage.CONFIRMED))
        assert len(first.alerts) == 1
        assert again.alerts == ()


class TestEpisodeLifecycle:
    def test_zero_credit_ends_the_episode(self):
        ladder = EscalationLadder()
        reach_probable(ladder)
        ladder.observe(status(0.0))
        assert ladder.awaiting_verification is False

    def test_a_new_episode_can_notify_again(self):
        ladder = EscalationLadder()
        reach_probable(ladder)
        ladder.record_verification(VerificationOutcome.PASS)
        ladder.observe(status(120.0, IsolationStage.CONFIRMED))
        ladder.observe(status(0.0))
        reach_probable(ladder)
        ladder.record_verification(VerificationOutcome.PASS)
        out = ladder.observe(status(120.0, IsolationStage.CONFIRMED))
        assert len(out.alerts) == 1

    def test_stray_verdict_is_ignored(self):
        out = EscalationLadder().record_verification(VerificationOutcome.PASS)
        assert out.alerts == ()
        assert out.credit_override is None
        assert any("no request pending" in n for n in out.notes)

    def test_verification_is_capped(self):
        """A verifier that always overturns must not suppress by exhaustion."""
        ladder = EscalationLadder()
        for _ in range(MAX_VERIFICATIONS_PER_EPISODE):
            assert reach_probable(ladder).request_verification is True
            ladder.record_verification(VerificationOutcome.OVERTURN)
        capped = reach_probable(ladder)
        assert capped.request_verification is False
        assert any("cap reached" in n for n in capped.notes)

        out = ladder.observe(status(120.0, IsolationStage.CONFIRMED))
        assert len(out.alerts) == 1
        assert out.alerts[0].confidence is AlertConfidence.UNVERIFIED
