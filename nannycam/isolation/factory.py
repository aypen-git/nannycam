"""Build the decision path from configuration, in one place.

Live monitoring and recorded clips both come through here, so a setting cannot
mean one thing to the camera and another to an uploaded file.
"""

from __future__ import annotations

from nannycam.config import PipelineConfig
from nannycam.isolation.accumulator import IsolationAccumulator
from nannycam.isolation.evidence import AdultStateEstimator
from nannycam.isolation.health import CameraHealthMonitor
from nannycam.isolation.pipeline import IsolationPipeline
from nannycam.isolation.verifier import RetrospectiveVerifier
from nannycam.tracker import Tracker


def build_pipeline(
    config: PipelineConfig,
    detector,
    verifier_detector=None,
    *,
    source_label: str | None = None,
    live: bool = True,
) -> IsolationPipeline:
    """Construct an :class:`IsolationPipeline` from ``config``.

    Args:
        detector: Runs on every sampled frame.
        verifier_detector: Used by the second look. Live monitoring passes a
            separate instance because the second look runs on another thread.
        live: Verify on a worker thread. Recordings verify inline, which makes
            the result the same on every run.
    """
    label = source_label or config.camera_name

    def estimator() -> AdultStateEstimator:
        return AdultStateEstimator(
            enter_window_seconds=config.adult_enter_window_seconds,
            enter_fraction=config.adult_enter_fraction,
            exit_window_seconds=config.adult_exit_window_seconds,
            exit_fraction=config.adult_exit_fraction,
        )

    return IsolationPipeline(
        detector,
        verifier=RetrospectiveVerifier(
            verifier_detector or detector, estimator_factory=estimator
        ),
        fps=config.detect_fps,
        buffer_seconds=max(config.buffer_seconds, config.ladder_probable_seconds * 1.5),
        source_label=label,
        async_verification=live,
        estimator=estimator(),
        accumulator=IsolationAccumulator(
            decay_k=config.isolation_decay_k,
            child_absent_grace_seconds=config.child_absent_grace_seconds,
            possible_seconds=config.ladder_possible_seconds,
            probable_seconds=config.ladder_probable_seconds,
            confirmed_seconds=config.ladder_confirmed_seconds,
            escalated_seconds=config.ladder_escalated_seconds,
        ),
        tracker=Tracker(
            max_age_frames=max(1, round(config.track_max_age_seconds * config.detect_fps))
        ),
        health_monitor=CameraHealthMonitor(
            unreadable_seconds=config.unknown_notify_seconds, source_label=label
        ),
    )
