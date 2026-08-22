"""Measure generalisation on footage we have never labelled or trained on.

Our test split is drawn from the same pool as training, so it answers "did this
learn the training distribution" and nothing else. It reported 86.4% localisation
recall - *better* than stock COCO - for a model that then found 18 people in a
clip where COCO found 50. Thirty hours of training and a clean test split hid
that completely.

This closes that hole using **stock COCO as a reference detector** rather than
ground truth. COCO's person class is domain-general in a way our fine-tune is
not, so "what fraction of COCO's people do we also find" is a usable proxy for
generalisation - and needs no annotation, which means any clip can become a
benchmark the moment it is downloaded.

What this is NOT: an accuracy measurement. COCO makes mistakes, it cannot tell
child from adult, and a score above 100% is possible if we find people it misses.
Read it as a *relative* signal about domain robustness, and read it alongside
the ordinary test-split metrics rather than instead of them.

Run::

    python -m model_training.ood_benchmark --clips nannycam/test-fixtures/*.mp4
    python -m model_training.ood_benchmark --models v5 v6n --clips a.mp4 b.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from nannycam.detect import registry

_REFERENCE = "yolo11n.pt"  # stock COCO, deliberately not one of ours


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    return inter / ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter + 1e-9)


def sample_frames(clip: Path, every: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(clip))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for index in range(0, total, every):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames


def score(model, frames, reference_boxes, conf: float, iou_thresh: float) -> dict:
    """Fraction of the reference detector's people that this model also finds."""
    found = missed = 0
    missed_heights: list[float] = []
    for frame, refs in zip(frames, reference_boxes):
        if not refs:
            continue
        preds = [b.xyxy[0].tolist() for b in model.predict(frame, conf=conf, verbose=False)[0].boxes]
        height = frame.shape[0]
        for ref in refs:
            if any(_iou(ref, p) >= iou_thresh for p in preds):
                found += 1
            else:
                missed += 1
                missed_heights.append((ref[3] - ref[1]) / height)
    total = found + missed
    return {
        "found": found,
        "total": total,
        "recall": found / total if total else float("nan"),
        # If the misses are all small, it is a scale problem. If they span every
        # size, it is a domain problem - and those need different fixes.
        "missed_median_height": float(np.median(missed_heights)) if missed_heights else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--clips", nargs="+", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=None,
                        help="registry keys (default: every available model)")
    parser.add_argument("--every", type=int, default=40, help="sample every Nth frame")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    from ultralytics import YOLO

    keys = args.models or [c.key for c in registry.available()]
    models = {}
    for key in keys:
        choice = registry.by_key(key)
        if choice is None or not choice.exists:
            print(f"skipping unknown/missing model: {key}")
            continue
        models[key] = YOLO(str(choice.path))
    if not models:
        raise SystemExit("no models to benchmark")

    reference = YOLO(_REFERENCE)
    print(f"reference detector: {_REFERENCE} (COCO person class)")
    print(f"models: {', '.join(models)}\n")

    overall = {k: [0, 0] for k in models}
    for clip in args.clips:
        if not clip.is_file():
            print(f"  missing clip: {clip}")
            continue
        frames = sample_frames(clip, args.every)
        ref_boxes = [
            [b.xyxy[0].tolist() for b in reference.predict(f, classes=[0], conf=args.conf, verbose=False)[0].boxes]
            for f in frames
        ]
        n_ref = sum(len(r) for r in ref_boxes)
        print(f"{clip.name}  ({len(frames)} frames, {n_ref} reference detections)")
        if not n_ref:
            print("  reference found nobody - not a useful benchmark clip\n")
            continue
        for key, model in models.items():
            s = score(model, frames, ref_boxes, args.conf, args.iou)
            overall[key][0] += s["found"]
            overall[key][1] += s["total"]
            flag = "  <-- weak" if s["recall"] < 0.6 else ""
            print(f"  {key:5} {s['recall'] * 100:>5.1f}%  ({s['found']}/{s['total']})"
                  f"   missed median height {s['missed_median_height']:.3f}{flag}")
        print()

    print("=" * 56)
    print(f"{'model':8} {'agreement with COCO':>22}")
    for key, (found, total) in overall.items():
        if total:
            print(f"  {key:6} {found / total * 100:>20.1f}%  ({found}/{total})")
    print("\nBelow ~60% means the model is missing people a general detector finds,")
    print("which is a domain-robustness problem regardless of what the test split says.")


if __name__ == "__main__":
    main()
