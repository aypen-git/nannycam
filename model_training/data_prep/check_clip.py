"""Vet a candidate clip before anyone spends hours annotating it.

Answers the only question that matters about new footage: does it contain what
our training set is *missing*, or more of what it already has too much of?

Subject scale is measured with **stock COCO yolo11n**, deliberately not our own
detector. Ours is the thing under repair - it under-detects small people, which
is the exact property being measured, so using it would report every clip as
"no small subjects" regardless of truth. COCO's person class is a neutral ruler.

Run::

    python -m model_training.data_prep.check_clip <video> [--category A]
    python -m model_training.data_prep.check_clip <video> --contact-sheet out.jpg

Exit code is 0 if the clip passes its category target, 1 if it does not, so it
can gate a batch of clips in a loop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# What each category of the shooting brief is supposed to deliver. The scale
# bands come from the measured gap between our training set (adult median 0.835
# of frame height, child 0.629) and real deployment footage (0.084-0.156 median).
CATEGORIES = {
    "A": {
        "label": "scale - deployment-distance subjects",
        "band": (0.05, 0.25),
        "min_in_band": 0.60,
        "note": "the whole point is small subjects; anything above 0.40 duplicates what we have",
    },
    "B": {
        "label": "overlap - child and adult in close contact",
        "band": (0.10, 0.50),
        "min_in_band": 0.30,
        "note": "shoot from category-A distance; close-ups duplicate existing data",
    },
    "C": {
        "label": "night / IR",
        "band": (0.05, 0.40),
        "min_in_band": 0.30,
        "note": "brightness should sit well below 60; saturation below 25 for true IR",
    },
    "D": {
        "label": "negatives - no people at all",
        "band": (0.0, 0.0),
        "min_in_band": 0.0,
        "note": "any confident person detection here is a problem, not a feature",
    },
    "E": {
        "label": "clarity / motion / occlusion",
        "band": (0.05, 0.50),
        "min_in_band": 0.30,
        "note": "sharpness should be well below our 356 training median",
    },
}

# Reference points for the appearance stats, so a number has something to mean.
TRAIN_REF = {"brightness": 162.1, "saturation": 62.4, "sharpness": 356.0}
DEPLOY_REF = {"brightness": (108, 141), "saturation": (52, 91), "scale": (0.084, 0.156)}


def probe(path: Path, sample_every: int = 20):
    """Return (metadata, per-frame appearance stats, sampled frames)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {path}")

    meta = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    meta["duration"] = meta["frames"] / meta["fps"] if meta["fps"] else 0.0
    meta["orientation"] = "portrait" if meta["height"] > meta["width"] else "landscape"

    stats, frames = {"brightness": [], "saturation": [], "sharpness": []}, []
    for index in range(0, meta["frames"], sample_every):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            continue
        frames.append((index, frame))
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        stats["brightness"].append(float(grey.mean()))
        stats["saturation"].append(float(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1].mean()))
        stats["sharpness"].append(float(cv2.Laplacian(grey, cv2.CV_64F).var()))
    cap.release()
    return meta, stats, frames


def measure_scale(frames, frame_height: int, conf: float = 0.25):
    """Height of every COCO person detection, as a fraction of frame height."""
    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")
    heights, per_frame = [], []
    for index, frame in frames:
        result = model.predict(frame, classes=[0], conf=conf, verbose=False)[0]
        this = [float(b.xyxy[0][3] - b.xyxy[0][1]) / frame_height for b in result.boxes]
        heights += this
        per_frame.append((index, sorted(this, reverse=True)))
    return heights, per_frame


def _bar(value: float, lo: float, hi: float, width: int = 28) -> str:
    """Crude inline histogram bar, so the report reads without a plot viewer."""
    filled = int(np.clip((value - lo) / (hi - lo + 1e-9), 0, 1) * width)
    return "█" * filled + "·" * (width - filled)


def report(path: Path, category: str | None, contact_sheet: Path | None) -> int:
    meta, stats, frames = probe(path)
    heights, per_frame = measure_scale(frames, meta["height"])
    spec = CATEGORIES.get((category or "").upper())
    problems: list[str] = []

    print(f"\n{'=' * 72}\n{path.name}\n{'=' * 72}")
    if spec:
        print(f"checked as category {category.upper()} - {spec['label']}\n")

    # --- format -------------------------------------------------------------
    print("FORMAT")
    print(f"  {meta['width']}x{meta['height']} {meta['orientation']}   "
          f"{meta['fps']:.0f} fps   {meta['duration']:.1f}s   {meta['frames']} frames")
    if meta["fps"] > 45:
        problems.append(
            f"{meta['fps']:.0f} fps is too high - a short shutter removes the motion blur "
            "real footage has. Shoot 24-30."
        )
    if max(meta["width"], meta["height"]) > 1920:
        problems.append(
            "Above 1080p. Downscaled high-res footage lacks the sensor noise and "
            "compression of a real stream; shoot at delivery resolution."
        )
    if meta["duration"] < 45:
        usable = int(meta["duration"] / 2.0)
        problems.append(
            f"{meta['duration']:.0f}s yields only ~{usable} non-duplicate frames at a 2s "
            "sampling interval. Aim for 60-120s per clip."
        )

    # --- appearance ---------------------------------------------------------
    print("\nAPPEARANCE            this clip      our training set    verdict")
    for key, lo, hi in [("brightness", 0, 255), ("saturation", 0, 150), ("sharpness", 0, 900)]:
        value = float(np.mean(stats[key]))
        ref = TRAIN_REF[key]
        direction = "darker" if key == "brightness" else ("softer" if key == "sharpness" else "flatter")
        verdict = f"{direction} than training" if value < ref else "similar to training"
        print(f"  {key:12s} {_bar(value, lo, hi)} {value:7.1f}   vs {ref:7.1f}   {verdict}")

    if spec and category.upper() == "C":
        if float(np.mean(stats["brightness"])) > 70:
            problems.append(
                f"Category C but mean brightness is {np.mean(stats['brightness']):.0f}. "
                "True night/IR should sit below 60 - dimming the lights is not enough."
            )
        if float(np.mean(stats["saturation"])) > 30:
            problems.append(
                f"Saturation {np.mean(stats['saturation']):.0f} means this still has colour. "
                "True IR is near-greyscale (below 25)."
            )

    # --- scale, the headline ------------------------------------------------
    print("\nSUBJECT SCALE (stock COCO person detections, height / frame height)")
    if not heights:
        print("  no people detected")
        if spec and spec["band"] == (0.0, 0.0):
            print("  -> correct for a negatives clip")
        else:
            problems.append("No people detected at all - check the clip is what you think it is.")
    else:
        array = np.array(heights)
        print(f"  n={len(array)}   min={array.min():.3f}   median={np.median(array):.3f}   max={array.max():.3f}")
        bins = [(0.0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.40), (0.40, 0.70), (0.70, 1.01)]
        for lo, hi in bins:
            count = int(((array >= lo) & (array < hi)).sum())
            marker = "  <- deployment lives here" if (lo, hi) in [(0.05, 0.10), (0.10, 0.20)] else ""
            print(f"    {lo:.2f}-{hi:.2f}  {count:4d}  {'█' * min(count, 40)}{marker}")

        if spec and spec["band"] != (0.0, 0.0):
            lo, hi = spec["band"]
            share = float(((array >= lo) & (array <= hi)).mean())
            print(f"\n  in category {category.upper()} target band {lo:.2f}-{hi:.2f}: "
                  f"{share * 100:.0f}% (need {spec['min_in_band'] * 100:.0f}%)")
            if share < spec["min_in_band"]:
                problems.append(
                    f"Only {share * 100:.0f}% of subjects are in the {lo:.2f}-{hi:.2f} band "
                    f"(need {spec['min_in_band'] * 100:.0f}%). Median is {np.median(array):.2f} - "
                    f"our training set is already at 0.63-0.84. {spec['note']}."
                )
        elif spec and (array > 0.05).sum():
            problems.append(
                f"{len(array)} people detected in a negatives clip. Category D must be empty of people."
            )

    if contact_sheet and frames:
        tiles = [cv2.resize(f, (426, 240)) for _, f in frames[:12]]
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        contact_sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(contact_sheet), grid)
        print(f"\ncontact sheet -> {contact_sheet}")

    print(f"\n{'-' * 72}")
    if problems:
        print("NEEDS WORK")
        for problem in problems:
            print(f"  x {problem}")
    else:
        print("PASSES - worth annotating")
    print()
    return 1 if problems else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--category", choices=sorted(CATEGORIES) + [c.lower() for c in CATEGORIES],
                        help="which section of SHOOTING_BRIEF.md this clip is for")
    parser.add_argument("--contact-sheet", type=Path, help="write a 12-frame grid here")
    args = parser.parse_args()
    sys.exit(report(args.video, args.category, args.contact_sheet))


if __name__ == "__main__":
    main()
