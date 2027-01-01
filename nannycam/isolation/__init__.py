"""Isolation v1 — the decision layer between detections and an alert.

The shipped logic (``nannycam.presence.IsolationMonitor``) resolves each frame to
``adult_present`` and zeroes a five-minute timer the instant that flag is true.
One noisy frame, in either class, destroys the count. That turns an ordinary
probabilistic detector into a system whose output is dominated by its single
worst frame.

This package replaces that with four ideas, each in its own module:

``evidence``
    Detections are noisy; belief should not be. Asymmetric hysteresis over
    trailing windows, so a returning adult must be *established*, not glimpsed.

``accumulator``
    Isolation is credit in seconds that accrues and decays, not a timer that
    resets. A three-second transit through frame is not supervision and should
    not erase four minutes.

``scene``
    Whether the frame can be reasoned about at all. Feeds the ``UNKNOWN`` state.
    Pixel statistics catch catastrophe; detector observation quality catches
    difficulty, and only as an aggregate over a window.

``ladder``
    Reaching a state is not sending a message. Detection is sensitive;
    notification is specific.

``verifier``
    Re-reads the buffered window before a parent is woken, forwards and
    backwards. Hindsight is the one advantage the live path can never have.

``health``
    What stops UNKNOWN from becoming a quieter kind of silence. A camera that
    cannot be read reaches the customer as a camera problem, never as nothing.

``pipeline``
    The flowchart in code: where the eight components have to agree with each
    other rather than merely work alone.

The rule that must never be relaxed: ``UNKNOWN`` never becomes ``ALONE``.
Absence of evidence is not evidence of absence, and every state here keeps
those two apart.
"""

from nannycam.isolation.accumulator import (
    IsolationAccumulator,
    IsolationStage,
    IsolationStatus,
    StageEvent,
)
from nannycam.isolation.evidence import (
    AdultState,
    AdultStateEstimator,
    ChildPresenceEstimator,
    EvidenceSample,
)
from nannycam.isolation.health import (
    CameraHealthAlert,
    CameraHealthMonitor,
    HealthEventKind,
)
from nannycam.isolation.ladder import (
    AlertConfidence,
    EscalationLadder,
    IsolationAlert,
    LadderOutcome,
    VerificationOutcome,
)
from nannycam.isolation.pipeline import IsolationPipeline, PipelineOutput
from nannycam.isolation.scene import (
    SceneHealthAssessor,
    SceneMetrics,
    SceneVerdict,
    measure,
)
from nannycam.isolation.verifier import RetrospectiveVerifier, VerificationResult

__all__ = [
    "AdultState",
    "AdultStateEstimator",
    "AlertConfidence",
    "CameraHealthAlert",
    "ChildPresenceEstimator",
    "CameraHealthMonitor",
    "EscalationLadder",
    "EvidenceSample",
    "HealthEventKind",
    "IsolationAccumulator",
    "IsolationAlert",
    "IsolationPipeline",
    "IsolationStage",
    "IsolationStatus",
    "LadderOutcome",
    "PipelineOutput",
    "RetrospectiveVerifier",
    "SceneHealthAssessor",
    "SceneMetrics",
    "SceneVerdict",
    "StageEvent",
    "VerificationOutcome",
    "VerificationResult",
    "measure",
]
