"""Lightweight multi-object tracker — persistent IDs across frames.

ByteTrack proper is a Kalman-filter-based prediction-and-matching algorithm;
this is the same idea without the motion model: each frame's detections are
optimally matched to existing tracks by IoU (via the Hungarian algorithm),
scoped per ``class_name`` so a baby box can never steal an adult's ID or vice
versa. Unmatched tracks survive for ``max_age_frames`` before being dropped,
so brief detection dropouts don't spawn a new ID.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from nannycam.types import Detection


def _iou(a: Detection, b: Detection) -> float:
    x1, y1 = max(a.x1, b.x1), max(a.y1, b.y1)
    x2, y2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _Track:
    track_id: int
    class_name: str
    last_box: Detection
    missed_frames: int = 0


class Tracker:
    """Assign persistent ``track_id`` values to per-frame detections.

    Example::

        tracker = Tracker()
        for frame in grabber:
            dets = detector.detect(frame)
            tracked = tracker.update(dets)  # same Detections, track_id filled in

    Args:
        iou_threshold: Minimum IoU to accept a match between a track and a new detection.
        max_age_frames: Frames a track may go unmatched before it is dropped.
    """

    def __init__(self, iou_threshold: float = 0.3, max_age_frames: int = 30) -> None:
        self.iou_threshold = iou_threshold
        self.max_age_frames = max_age_frames
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def reset(self) -> None:
        """Clear all track state — call between clips when reusing one instance."""
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: list[Detection]) -> list[Detection]:
        """Match ``detections`` against existing tracks and assign ``track_id``.

        Args:
            detections: Current-frame detections from :class:`~nannycam.detect.PersonBabyDetector`.

        Returns:
            New list of :class:`~nannycam.types.Detection`, same order and content,
            with ``track_id`` populated.
        """
        assigned: list[Detection | None] = [None] * len(detections)
        matched_track_ids: set[int] = set()

        for class_name in {d.class_name for d in detections}:
            det_idxs = [i for i, d in enumerate(detections) if d.class_name == class_name]
            track_ids = [tid for tid, t in self._tracks.items() if t.class_name == class_name]
            if not track_ids or not det_idxs:
                continue

            cost = np.ones((len(track_ids), len(det_idxs)))
            for r, tid in enumerate(track_ids):
                for c, di in enumerate(det_idxs):
                    cost[r, c] = 1.0 - _iou(self._tracks[tid].last_box, detections[di])

            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] > 1.0 - self.iou_threshold:
                    continue  # best available match still too weak an overlap
                tid = track_ids[r]
                di = det_idxs[c]
                assigned[di] = replace(detections[di], track_id=tid)
                self._tracks[tid] = _Track(tid, class_name, assigned[di], 0)
                matched_track_ids.add(tid)

        for i, det in enumerate(detections):
            if assigned[i] is None:
                tid = self._next_id
                self._next_id += 1
                assigned[i] = replace(det, track_id=tid)
                self._tracks[tid] = _Track(tid, det.class_name, assigned[i], 0)
                matched_track_ids.add(tid)

        for tid in list(self._tracks):
            if tid not in matched_track_ids:
                self._tracks[tid].missed_frames += 1
                if self._tracks[tid].missed_frames > self.max_age_frames:
                    del self._tracks[tid]

        return [d for d in assigned if d is not None]
