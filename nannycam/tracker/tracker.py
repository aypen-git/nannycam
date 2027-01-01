"""Lightweight multi-object tracker — persistent IDs, and a stable class per person.

ByteTrack proper is a Kalman-filter-based prediction-and-matching algorithm; this
is the same idea without the motion model: each frame's detections are optimally
matched to existing tracks by IoU via the Hungarian algorithm. Unmatched tracks
survive for ``max_age_frames`` before being dropped, so brief detection dropouts
do not spawn a new ID.

**Association is on geometry, identity is by vote.** An earlier version scoped
matching per ``class_name``, so a child box could never take an adult's ID. That
protects against one failure and creates a worse one: when the detector's class
flickers on a *single* person - adult, child, adult across three frames - per-class
scoping tears them into three tracks. Downstream, an adult who flickers is an
adult who left, which is exactly the instability the isolation logic must not see.

So detections match tracks by overlap regardless of class, and each track holds a
confidence-weighted vote over its own history. The emitted ``class_name`` is the
vote, not the frame. A person seen as an adult in nine frames of ten stays an
adult through the tenth.

The original concern is kept as a *soft* cost rather than discarded: matching a
detection to a track of a different class is penalised, so genuine flicker on one
person is absorbed while two people passing close together still resist swapping.
Acceptance is gated on raw IoU, so the penalty biases which match is chosen and
never manufactures one that geometry does not support.

Callers wanting the detector's raw per-frame opinion should read it from the
detector output before tracking; this stage deliberately returns the stabilised
view. Scene-health measurement is one such caller - it is assessing the detector,
so it must see what the detector actually said.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace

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
    last_box: Detection
    missed_frames: int = 0
    # class name -> summed detection confidence. Lifetime rather than recency
    # weighted: a person's class does not genuinely change, so every observation
    # is evidence about the same question.
    votes: dict[str, float] = field(default_factory=lambda: defaultdict(float))

    @property
    def class_name(self) -> str:
        return max(self.votes.items(), key=lambda kv: kv[1])[0]

    def observe(self, detection: Detection) -> None:
        self.votes[detection.class_name] += detection.confidence
        self.last_box = detection
        self.missed_frames = 0


class Tracker:
    """Assign persistent ``track_id`` values and a voted ``class_name``.

    Example::

        tracker = Tracker()
        for frame in grabber:
            raw = detector.detect(frame)          # per-frame opinion
            tracked = tracker.update(raw)          # stabilised identity

    Args:
        iou_threshold: Minimum overlap to accept a match at all.
        max_age_frames: Frames a track may go unmatched before it is dropped.
            Short by design. A track that outlives the person holds the isolation
            timer reset, so if an adult leaves while occluded a long-lived track
            suppresses a real alert. A stale track is a missed alert (safety); a
            dropped track is a false alert (nuisance). At 5 fps this default is
            two seconds.
        class_switch_penalty: Added to the match cost when a detection's class
            disagrees with a track's current vote. Discourages two people
            swapping identity without preventing one person's class from
            flickering. Zero restores pure-geometry matching.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_age_frames: int = 10,
        class_switch_penalty: float = 0.2,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age_frames = max_age_frames
        self.class_switch_penalty = class_switch_penalty
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def reset(self) -> None:
        """Clear all track state — call between clips when reusing one instance."""
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: list[Detection]) -> list[Detection]:
        """Match ``detections`` against existing tracks and stabilise their class.

        Args:
            detections: Current-frame detections from
                :class:`~nannycam.detect.PersonBabyDetector`.

        Returns:
            New list of :class:`~nannycam.types.Detection`, same order, with
            ``track_id`` populated and ``class_name`` replaced by the track's
            voted class.
        """
        assigned: list[Detection | None] = [None] * len(detections)
        matched: set[int] = set()

        track_ids = list(self._tracks)
        if track_ids and detections:
            cost = np.empty((len(track_ids), len(detections)))
            overlap = np.empty_like(cost)
            for r, tid in enumerate(track_ids):
                track = self._tracks[tid]
                for c, det in enumerate(detections):
                    overlap[r, c] = _iou(track.last_box, det)
                    penalty = (
                        self.class_switch_penalty
                        if det.class_name != track.class_name
                        else 0.0
                    )
                    cost[r, c] = 1.0 - overlap[r, c] + penalty

            for r, c in zip(*linear_sum_assignment(cost)):
                # Gate on raw overlap, never on the penalised cost: the penalty
                # is there to choose between candidate matches, not to veto one
                # that geometry supports.
                if overlap[r, c] < self.iou_threshold:
                    continue
                tid = track_ids[r]
                self._tracks[tid].observe(detections[c])
                assigned[c] = replace(
                    detections[c], track_id=tid, class_name=self._tracks[tid].class_name
                )
                matched.add(tid)

        for i, det in enumerate(detections):
            if assigned[i] is not None:
                continue
            tid = self._next_id
            self._next_id += 1
            track = _Track(track_id=tid, last_box=det)
            track.observe(det)
            self._tracks[tid] = track
            assigned[i] = replace(det, track_id=tid, class_name=track.class_name)
            matched.add(tid)

        for tid in list(self._tracks):
            if tid not in matched:
                self._tracks[tid].missed_frames += 1
                if self._tracks[tid].missed_frames > self.max_age_frames:
                    del self._tracks[tid]

        return [d for d in assigned if d is not None]
