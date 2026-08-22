"""Body keypoint estimation for tracked subjects."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from nannycam.types import Detection, Frame, Keypoint, PoseResult

# COCO-17 skeleton for debug overlays
_SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

_KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)


class PoseEstimator:
    """Estimate body keypoints inside person/baby bounding boxes.

    Primary backend is Ultralytics YOLO-pose (easiest cross-platform setup).
    Swap ``model_name`` for a MoveNet export when that path is wired in Week 3.

    Example::

        pose = PoseEstimator()
        results = pose.estimate(frame, detections)
        debug = pose.visualize_skeleton(frame.bgr, results[0])

    Args:
        model_name: Ultralytics pose model identifier or local ``.pt`` path.
        confidence_threshold: Minimum per-keypoint confidence to include.
        device: Inference device (``"cpu"``, ``"mps"``, ``"cuda"``).
    """

    def __init__(
        self,
        model_name: str = "yolov8n-pose.pt",
        confidence_threshold: float = 0.3,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.device = device
        self._model = None

    def load(self) -> None:
        """Load pose model weights."""
        from ultralytics import YOLO

        self._model = YOLO(self.model_name)
        self._model.to(self.device)

    def estimate(self, frame: Frame, detections: list[Detection]) -> list[PoseResult]:
        """Estimate keypoints for each detection in the frame.

        When ``track_id`` is set on a detection, it is propagated to the
        corresponding :class:`~nannycam.types.PoseResult`.

        Args:
            frame: Source video frame.
            detections: Bounding boxes from :class:`~nannycam.detect.PersonBabyDetector`.

        Returns:
            One :class:`~nannycam.types.PoseResult` per detection that yields keypoints.
        """
        if self._model is None:
            self.load()

        assert self._model is not None
        results: list[PoseResult] = []

        for det in detections:
            crop = frame.bgr[det.y1 : det.y2, det.x1 : det.x2]
            if crop.size == 0:
                continue

            pred = self._model(crop, verbose=False)[0]
            if pred.keypoints is None or len(pred.keypoints.data) == 0:
                continue

            kpts_raw = pred.keypoints.data[0].tolist()
            keypoints: list[Keypoint] = []
            for i, (x, y, conf) in enumerate(kpts_raw):
                if conf < self.confidence_threshold:
                    continue
                name = _KEYPOINT_NAMES[i] if i < len(_KEYPOINT_NAMES) else f"kp_{i}"
                keypoints.append(
                    Keypoint(name=name, x=x + det.x1, y=y + det.y1, confidence=conf)
                )

            if keypoints:
                track_id = det.track_id if det.track_id is not None else -1
                results.append(PoseResult(track_id=track_id, keypoints=tuple(keypoints)))

        return results

    def visualize_skeleton(
        self,
        frame_bgr: np.ndarray,
        pose: PoseResult,
        *,
        point_color: tuple[int, int, int] = (0, 255, 0),
        bone_color: tuple[int, int, int] = (0, 200, 255),
    ) -> np.ndarray:
        """Draw keypoints and bones on a copy of ``frame_bgr`` for debugging.

        Returns:
            Annotated BGR image (does not mutate the input array).
        """
        canvas = frame_bgr.copy()
        by_name = {kp.name: kp for kp in pose.keypoints}

        for kp in pose.keypoints:
            cv2.circle(canvas, (int(kp.x), int(kp.y)), 4, point_color, -1)

        for a, b in _SKELETON:
            if a >= len(_KEYPOINT_NAMES) or b >= len(_KEYPOINT_NAMES):
                continue
            ka = by_name.get(_KEYPOINT_NAMES[a])
            kb = by_name.get(_KEYPOINT_NAMES[b])
            if ka and kb:
                cv2.line(
                    canvas,
                    (int(ka.x), int(ka.y)),
                    (int(kb.x), int(kb.y)),
                    bone_color,
                    2,
                )
        return canvas
