"""Slap / shake heuristic rule chain on pose keypoint history."""

from __future__ import annotations

from dataclasses import dataclass

from nannycam.types import Keypoint, PoseResult

_WRIST_NAMES = ("left_wrist", "right_wrist")
_BABY_TARGETS = ("nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip")


@dataclass(frozen=True)
class ImpactGateResult:
    """Output of the proximity → velocity → recoil rule chain."""

    triggered: bool
    confidence: float
    proximity_hit: bool
    velocity_hit: bool
    recoil_hit: bool


@dataclass(frozen=True)
class ImpactDiagnostics:
    """Raw geometry values behind an :class:`ImpactGateResult`, for debug UIs.

    ``check()`` only returns booleans + an aggregate confidence; this exposes the
    actual pixel distance/velocity numbers and the keypoint locations that produced
    them, so a visualizer can draw the proximity circle / velocity arrow it used.
    """

    result: ImpactGateResult
    proximity_distance_px: float | None
    proximity_wrist_point: tuple[float, float] | None
    proximity_target_point: tuple[float, float] | None
    velocity_px_per_frame: float | None
    velocity_keypoint_name: str | None
    velocity_from_point: tuple[float, float] | None
    velocity_to_point: tuple[float, float] | None


def merge_adult_baby_pose(adult: PoseResult | None, baby: PoseResult | None) -> PoseResult | None:
    """Combine one frame's adult-wrist and baby-torso keypoints into a single pose.

    :class:`ImpactGate` reasons about wrist-to-baby proximity/velocity, but the
    wrist and the baby torso keypoints come from two separately tracked subjects
    once :class:`~nannycam.tracker.Tracker` is in the loop. Callers build a rolling
    history of these merged, per-frame poses and feed that history to
    :meth:`ImpactGate.check` / :meth:`ImpactGate.diagnostics`.

    Args:
        adult: Latest :class:`~nannycam.types.PoseResult` for the tracked adult, or ``None``.
        baby: Latest :class:`~nannycam.types.PoseResult` for the tracked baby, or ``None``.

    Returns:
        A synthetic ``track_id=-1`` pose holding only the keypoints the gate cares
        about, or ``None`` if neither subject contributed any.
    """
    keypoints: list[Keypoint] = []
    if adult is not None:
        keypoints.extend(kp for kp in adult.keypoints if kp.name in _WRIST_NAMES)
    if baby is not None:
        keypoints.extend(kp for kp in baby.keypoints if kp.name in _BABY_TARGETS)
    if not keypoints:
        return None
    return PoseResult(track_id=-1, keypoints=tuple(keypoints))


class ImpactGate:
    """Evaluate impact/shake heuristics on rolling pose history.

    Rule chain (Week 6)
    -------------------
    1. **Proximity** — adult wrist keypoints within ``proximity_radius_px`` of
       baby head/torso keypoints.
    2. **Velocity** — frame-to-frame keypoint displacement exceeds
       ``velocity_threshold`` px/frame on wrist or baby torso.
    3. **Recoil** — baby head/torso shows acceleration spike within
       ``recoil_window_frames`` after a velocity hit.

    A downstream action-recognition model (X3D / MoViNet) provides confirmation
    in the full pipeline; this class implements the geometry-only gate.

    ``pose_history`` entries are expected to already interleave adult wrist and
    baby torso keypoints per frame — build them with :func:`merge_adult_baby_pose`
    once detections carry separate adult/baby track IDs.

    Example::

        gate = ImpactGate(proximity_radius_px=80, velocity_threshold=120)
        result = gate.check(pose_history)
        diag = gate.diagnostics(pose_history)  # same math, raw numbers for debug UIs

    Args:
        proximity_radius_px: Max pixel distance for wrist-to-baby proximity.
        velocity_threshold: Min per-frame keypoint displacement (pixels).
        recoil_window_frames: Frames after velocity spike to check baby recoil.
    """

    _WRIST_NAMES = _WRIST_NAMES
    _BABY_TARGETS = _BABY_TARGETS

    def __init__(
        self,
        proximity_radius_px: float = 80.0,
        velocity_threshold: float = 120.0,
        recoil_window_frames: int = 10,
    ) -> None:
        self.proximity_radius_px = proximity_radius_px
        self.velocity_threshold = velocity_threshold
        self.recoil_window_frames = recoil_window_frames

    def check(self, pose_history: list[PoseResult]) -> ImpactGateResult:
        """Run the full rule chain on a time-ordered pose history.

        Args:
            pose_history: Recent merged :class:`~nannycam.types.PoseResult` samples,
                oldest first (see :func:`merge_adult_baby_pose`).

        Returns:
            :class:`ImpactGateResult` with per-stage booleans and aggregate confidence.
        """
        if len(pose_history) < 2:
            return ImpactGateResult(False, 0.0, False, False, False)

        proximity = self._check_proximity(pose_history[-1])
        velocity = self._check_velocity(pose_history)
        recoil = self._check_recoil(pose_history) if velocity else False

        triggered = proximity and velocity and recoil
        hits = sum([proximity, velocity, recoil])
        confidence = hits / 3.0

        return ImpactGateResult(
            triggered=triggered,
            confidence=confidence,
            proximity_hit=proximity,
            velocity_hit=velocity,
            recoil_hit=recoil,
        )

    def diagnostics(self, pose_history: list[PoseResult]) -> ImpactDiagnostics:
        """Return the raw distance/velocity numbers behind :meth:`check`.

        Safe to call with fewer than 2 frames (returns ``None`` fields as data
        becomes available), unlike :meth:`check` which requires at least 2.
        """
        pair = self._proximity_pair(pose_history[-1]) if pose_history else None
        peak = self._velocity_peak(pose_history) if len(pose_history) >= 2 else None
        result = self.check(pose_history)

        return ImpactDiagnostics(
            result=result,
            proximity_distance_px=pair[2] if pair else None,
            proximity_wrist_point=(pair[0].x, pair[0].y) if pair else None,
            proximity_target_point=(pair[1].x, pair[1].y) if pair else None,
            velocity_px_per_frame=peak[0] if peak else None,
            velocity_keypoint_name=peak[1] if peak else None,
            velocity_from_point=(peak[2].x, peak[2].y) if peak else None,
            velocity_to_point=(peak[3].x, peak[3].y) if peak else None,
        )

    def _kp(self, pose: PoseResult, name: str) -> Keypoint | None:
        return next((k for k in pose.keypoints if k.name == name), None)

    def _proximity_pair(self, pose: PoseResult) -> tuple[Keypoint, Keypoint, float] | None:
        """Return the (wrist, target, distance) pair with the smallest distance, if any."""
        wrists = [w for w in (self._kp(pose, n) for n in self._WRIST_NAMES) if w]
        targets = [t for t in (self._kp(pose, n) for n in self._BABY_TARGETS) if t]
        if not wrists or not targets:
            return None

        best: tuple[Keypoint, Keypoint, float] | None = None
        for w in wrists:
            for t in targets:
                d = ((w.x - t.x) ** 2 + (w.y - t.y) ** 2) ** 0.5
                if best is None or d < best[2]:
                    best = (w, t, d)
        return best

    def _check_proximity(self, pose: PoseResult) -> bool:
        pair = self._proximity_pair(pose)
        return pair is not None and pair[2] <= self.proximity_radius_px

    def _velocity_peak(self, history: list[PoseResult]) -> tuple[float, str, Keypoint, Keypoint] | None:
        """Return (speed, keypoint_name, prev_point, curr_point) for the fastest watched keypoint."""
        prev, curr = history[-2], history[-1]
        best: tuple[float, str, Keypoint, Keypoint] | None = None
        for name in self._WRIST_NAMES + self._BABY_TARGETS:
            a, b = self._kp(prev, name), self._kp(curr, name)
            if a and b:
                speed = ((b.x - a.x) ** 2 + (b.y - a.y) ** 2) ** 0.5
                if best is None or speed > best[0]:
                    best = (speed, name, a, b)
        return best

    def _check_velocity(self, history: list[PoseResult]) -> bool:
        peak = self._velocity_peak(history)
        return peak is not None and peak[0] >= self.velocity_threshold

    def _check_recoil(self, history: list[PoseResult]) -> bool:
        window = history[-self.recoil_window_frames :]
        if len(window) < 3:
            return False

        speeds: list[float] = []
        for i in range(1, len(window)):
            for name in self._BABY_TARGETS:
                a, b = self._kp(window[i - 1], name), self._kp(window[i], name)
                if a and b:
                    speeds.append(((b.x - a.x) ** 2 + (b.y - a.y) ** 2) ** 0.5)

        if len(speeds) < 2:
            return False

        # Recoil = acceleration spike on baby keypoints after contact
        deltas = [speeds[i] - speeds[i - 1] for i in range(1, len(speeds))]
        return max(deltas) >= self.velocity_threshold * 0.5
