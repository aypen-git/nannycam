"""Escalation and notification policy — reaching a state is not sending a message.

Detection is biased toward sensitivity; notification toward specificity. This
module is the seam between them, and the retrospective verifier is what makes
the separation worth having: alert latency is already minutes, so seconds of
compute before notifying are free, and a verifier reading the buffered window
*non-causally* is a strictly stronger detector than the live path on the same
footage. It can see the adult who reappears two seconds after the timer expired.

The verifier has four outcomes, and conflating any two of them causes a
different failure:

``PASS``
    Notify, marked verified.
``OVERTURN``
    The verifier positively found an adult the live path missed. Cancel, demote
    the episode, and keep it - an overturned candidate is a labelled error, the
    highest-value training data the system produces.
``INCONCLUSIVE``
    The verifier could not confirm, or did not answer in time. **Notify anyway,
    marked unverified.** The live path had already established a healthy scene
    and accrued the credit before the verifier was invoked, so a verifier that
    cannot confirm is a failure of *additional* confirmation - not evidence
    against the hypothesis. Suppressing here would convert a verifier fault into
    silence, and silence is the failure this system exists to prevent.
``SCENE_DEGRADED``
    The verifier found the buffered window unreadable. That is different in
    kind: it means the credit was accrued on frames that should never have
    counted, so the live scene assessor was wrong. Clear the credit and route to
    camera health. The customer still hears something - the true thing - so this
    is not silence either.

Verification is requested on entering ``PROBABLE`` and consumed on reaching
``CONFIRMED``. The gap between those rungs is the verifier's time budget; a
verdict that has not arrived by ``CONFIRMED`` is treated as ``INCONCLUSIVE``
rather than being waited for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from nannycam.isolation.accumulator import IsolationStage, IsolationStatus

# After this many overturned candidates in one episode, stop re-verifying and
# treat further crossings as inconclusive. Without a cap, a verifier that
# reliably overturns a persistent condition would loop forever and the episode
# would never surface at all - suppression by exhaustion.
MAX_VERIFICATIONS_PER_EPISODE = 3


class VerificationOutcome(Enum):
    PASS = "pass"
    OVERTURN = "overturn"
    INCONCLUSIVE = "inconclusive"
    SCENE_DEGRADED = "scene_degraded"


class AlertConfidence(Enum):
    VERIFIED = "verified"
    UNVERIFIED = "unverified"


@dataclass(frozen=True)
class IsolationAlert:
    """A notification the policy has decided is worth a parent's attention."""

    timestamp: float
    stage: IsolationStage
    tier: int                    # 1 = confirmed, 2 = escalated; matches legacy sinks
    credit_seconds: float
    confidence: AlertConfidence
    message: str
    source_label: str = "camera"


@dataclass(frozen=True)
class LadderOutcome:
    """What the pipeline should do as a result of one observation.

    Declarative on purpose: the ladder decides, the pipeline acts. That keeps
    this class free of the detector, the buffer and the notifier, so the policy
    is testable without any of them.
    """

    alerts: tuple[IsolationAlert, ...] = ()
    request_verification: bool = False
    camera_health: bool = False
    near_miss: bool = False
    credit_override: float | None = None   # None = leave the accumulator alone
    notes: tuple[str, ...] = field(default_factory=tuple)


def format_isolation_message(credit_seconds: float, tier: int, confidence: AlertConfidence) -> str:
    minutes = credit_seconds / 60.0
    duration = f"{credit_seconds:.0f}s" if credit_seconds < 90 else f"{minutes:.1f} min"
    lead = "Child still alone" if tier >= 2 else "Child alone"
    suffix = "" if confidence is AlertConfidence.VERIFIED else " (unverified)"
    return f"{lead} for {duration}{suffix}"


class EscalationLadder:
    """Turns accumulator stage events into notification decisions.

    Args:
        demote_to_seconds: Credit an overturned episode is reset to. Should sit
            in the POSSIBLE band so the episode survives for review and can
            re-escalate if the condition genuinely persists.
        source_label: Feed identifier attached to alerts.
    """

    def __init__(self, demote_to_seconds: float = 15.0, source_label: str = "camera") -> None:
        self.demote_to_seconds = demote_to_seconds
        self.source_label = source_label
        self._pending = False
        self._verdict: VerificationOutcome | None = None
        self._verifications = 0
        self._notified: set[IsolationStage] = set()

    @property
    def awaiting_verification(self) -> bool:
        return self._pending

    def observe(self, status: IsolationStatus) -> LadderOutcome:
        """Fold in one accumulator status and return what to do about it."""
        if status.credit_seconds <= 0.0:
            self._end_episode()
            return LadderOutcome()

        alerts: list[IsolationAlert] = []
        notes: list[str] = []
        request = False

        for event in status.events:
            if event.stage is IsolationStage.PROBABLE:
                if self._verifications < MAX_VERIFICATIONS_PER_EPISODE:
                    self._pending = True
                    self._verdict = None
                    request = True
                else:
                    notes.append(
                        f"verification cap reached ({MAX_VERIFICATIONS_PER_EPISODE}); "
                        "treating further crossings as inconclusive"
                    )
            elif event.stage in (IsolationStage.CONFIRMED, IsolationStage.ESCALATED):
                if event.stage in self._notified:
                    continue
                confidence = (
                    AlertConfidence.VERIFIED
                    if self._verdict is VerificationOutcome.PASS
                    else AlertConfidence.UNVERIFIED
                )
                if self._pending:
                    notes.append("verifier did not answer within the ladder gap")
                tier = 2 if event.stage is IsolationStage.ESCALATED else 1
                self._notified.add(event.stage)
                alerts.append(
                    IsolationAlert(
                        timestamp=event.timestamp,
                        stage=event.stage,
                        tier=tier,
                        credit_seconds=event.credit_seconds,
                        confidence=confidence,
                        message=format_isolation_message(
                            event.credit_seconds, tier, confidence
                        ),
                        source_label=self.source_label,
                    )
                )

        return LadderOutcome(
            alerts=tuple(alerts),
            request_verification=request,
            notes=tuple(notes),
        )

    def record_verification(self, outcome: VerificationOutcome) -> LadderOutcome:
        """Accept a verdict for the verification most recently requested."""
        if not self._pending:
            # A verdict for an episode that has already ended or been decided.
            # Dropping it is correct; acting on it would apply one episode's
            # evidence to another.
            return LadderOutcome(notes=("verdict arrived with no request pending; ignored",))

        self._pending = False
        self._verdict = outcome
        self._verifications += 1

        if outcome is VerificationOutcome.OVERTURN:
            return LadderOutcome(
                near_miss=True,
                credit_override=self.demote_to_seconds,
                notes=("verifier found an adult the live path missed; demoted to POSSIBLE",),
            )

        if outcome is VerificationOutcome.SCENE_DEGRADED:
            # The credit was accrued on frames the verifier says were unreadable,
            # so the live scene assessor was wrong and the episode rests on
            # nothing. Clearing it is what stops an unreadable camera from
            # notifying anyway on the next sample.
            return LadderOutcome(
                camera_health=True,
                credit_override=0.0,
                notes=("verifier found the buffered window unreadable; "
                       "credit cleared and routed to camera health",),
            )

        return LadderOutcome(notes=(f"verification {outcome.value}",))

    def reset(self) -> None:
        self._end_episode()

    # -- internals ---------------------------------------------------------

    def _end_episode(self) -> None:
        self._pending = False
        self._verdict = None
        self._verifications = 0
        self._notified.clear()
