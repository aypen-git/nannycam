"""Shared data types passed between pipeline modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


class SeverityTier(IntEnum):
    """Alert severity tiers produced by EventScorer."""

    TIER_0 = 0  # weak signal, log only
    TIER_1 = 1  # isolation tier 1 or unattended crying
    TIER_2 = 2  # impact confirmed or isolation tier 2
    TIER_3 = 3  # repeated tier-2 within rolling window


@dataclass(frozen=True)
class Frame:
    """A single video frame with metadata."""

    index: int
    timestamp: float  # seconds since stream start
    bgr: Any  # numpy.ndarray — typed loosely to avoid hard numpy import at module load


@dataclass(frozen=True)
class Detection:
    """A bounding-box detection from the YOLO detector."""

    class_name: str  # "child" | "adult" | "person"
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    track_id: int | None = None


@dataclass(frozen=True)
class Keypoint:
    """A single body keypoint."""

    name: str
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class PoseResult:
    """Pose estimation output for one tracked subject."""

    track_id: int
    keypoints: tuple[Keypoint, ...]


@dataclass(frozen=True)
class PresenceFrame:
    """Per-frame presence booleans fed to IsolationMonitor."""

    timestamp: float
    baby_present: bool
    adult_present: bool


@dataclass(frozen=True)
class CrySample:
    """One cry-classifier output for a short audio window."""

    timestamp: float
    is_crying: bool
    confidence: float


@dataclass
class PipelineEvent:
    """A scored event emitted by EventScorer and forwarded to alerts/dashboard."""

    event_id: str
    timestamp: float
    tier: SeverityTier
    source: str  # "isolation" | "crying" | "impact"
    message: str
    snapshot_path: str | None = None
    clip_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
