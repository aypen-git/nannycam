#!/usr/bin/env python3
"""Draft an adult-present interval CSV for a human to correct.

Labelling from scratch means scrubbing every clip and reading off timestamps.
Correcting a draft means watching once and adjusting boundaries, which is the
difference between an hour and fifteen minutes.

The draft comes from stock COCO (2+ people in frame implies an adult), collapsed
into intervals with a short gap-bridge so single-frame dropouts do not shatter
one interval into forty.

Deliberately written to ``truth_adult_intervals.draft.csv``, NOT to the filename
eval_isolation.py reads. COCO-derived truth is exactly what produced a confident
and wrong claim about the product once already; it must not be able to enter the
pipeline wearing the label "ground truth" without a person having looked at it.
Review, correct, then rename.

Run::

    python scripts/draft_truth_intervals.py
    python scripts/draft_truth_intervals.py --fps 3 --bridge 2.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent.parent))

OUT = Path(__file__).parent.parent / "truth_adult_intervals.draft.csv"


def intervals_for(clip: Path, fps: int, bridge: float, conf: float) -> tuple[list, float]:
    """(start, end) spans where COCO sees 2+ people, plus the clip duration."""
    from ultralytics import YOLO

    coco = YOLO("yolo11n.pt")
    cap = cv2.VideoCapture(str(clip))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(src_fps / fps))

    hits: list[float] = []
    for index in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            continue
        boxes = coco.predict(frame, classes=[0], conf=conf, verbose=False)[0].boxes
        if len(boxes) >= 2:
            hits.append(index / src_fps)
    cap.release()

    spans: list[list[float]] = []
    for t in hits:
        if spans and t - spans[-1][1] <= bridge:
            spans[-1][1] = t
        else:
            spans.append([t, t])
    return spans, (n / src_fps if src_fps else 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fps", type=int, default=3)
    parser.add_argument("--bridge", type=float, default=2.0,
                        help="merge spans separated by less than this many seconds")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    from model_training import config

    clips = [Path(c) for c in config.ISOLATION_EVAL_CLIPS if Path(c).is_file()]

    lines = [
        "# DRAFT - machine-generated from stock COCO, NOT ground truth.",
        "# Watch each clip, correct the boundaries, delete this header block,",
        "# then rename to truth_adult_intervals.csv so eval_isolation.py picks it up.",
        "#",
        "# An interval means: an adult is present in frame from start_s to end_s.",
        "# Most clips need one line. A clip with no adult at all needs no line.",
        "#",
        "# Known blind spot in this draft: the rule is '2+ people in frame', so a",
        "# room holding several CHILDREN and no adult scores as adult-present. That",
        "# is a daycare, i.e. the product's core scene. Anywhere the child count is",
        "# high, treat the draft as unverified.",
        "#",
        "# clip_stem, start_s, end_s",
    ]
    for clip in clips:
        spans, duration = intervals_for(clip, args.fps, args.bridge, args.conf)
        covered = sum(b - a for a, b in spans)
        pct = covered / duration * 100 if duration else 0
        lines.append(f"# {clip.stem}  ({duration:.1f}s, COCO sees an adult for "
                     f"{covered:.1f}s = {pct:.0f}%)")
        if pct < 25:
            lines.append("#   ^ THIN: COCO rarely saw 2+ people here. Either the adult is "
                         "genuinely absent most of the time, or the adult is hard to detect - "
                         "which is exactly what we are trying to measure. Check by eye.")
        for a, b in spans:
            # A span covering one sample is far more often a spurious second
            # detection than a real one-frame adult appearance. Flagged rather
            # than dropped: which it is, is a judgement for the reviewer.
            note = ",  # single sample - likely noise, delete unless real" \
                if b - a < 1.0 / args.fps else ""
            lines.append(f"{clip.stem},{a:.1f},{b:.1f}{note}")
        if not spans:
            lines.append(f"# {clip.stem}: COCO saw no adult anywhere - verify by eye")
        print(f"{clip.stem[:52]:52} {len(spans):>3} spans  {covered:6.1f}s / {duration:.1f}s",
              flush=True)

    OUT.write_text("\n".join(lines) + "\n")
    print(f"\nDraft written to {OUT}")
    print("Review it, correct the boundaries, then rename to truth_adult_intervals.csv")


if __name__ == "__main__":
    main()
