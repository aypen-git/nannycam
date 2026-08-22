"""Extract annotation-ready frames from a video, named so grouping survives.

Uses OpenCV rather than ffmpeg, so it works with the project venv and needs no
extra install.

**The naming is the point.** The dataset builder assigns *whole videos* to one
split, so frames taken seconds apart can never straddle the train/test
boundary. It recognises frames of one video by a shared prefix before a
trailing ``_<index>`` of at least three digits. Name them anything else and
every frame becomes its own group, near-duplicates land on both sides of the
split, and validation quietly scores images the model trained on.

Run::

    python -m model_training.data_prep.extract_frames video.mp4
    python -m model_training.data_prep.extract_frames video.mp4 --every 3.6
    python -m model_training.data_prep.extract_frames neg_empty_room.mp4 --negatives
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2

from model_training.data_prep import grouping

# Anything outside this becomes an underscore, so a clip name with spaces or
# dots ("Holding positions 360P.mp4") still yields a clean, stable group id.
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")


def clip_name(video: Path) -> str:
    """Return the group id every frame of this video will share."""
    stem = _UNSAFE.sub("_", video.stem).strip("_")
    # A stem ending in a run of digits would be eaten by the frame-index regex,
    # merging this clip with whatever else shares the truncated name.
    if re.search(r"_\d{3,}$", stem):
        stem += "x"
    return stem


def extract(
    video: Path,
    every: float,
    out_dir: Path,
    *,
    negatives: bool = False,
    limit: int | None = None,
) -> tuple[int, str]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"Cannot open {video}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(fps * every))
    name = clip_name(video)

    images = out_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    labels = out_dir / "labels"
    if negatives:
        labels.mkdir(parents=True, exist_ok=True)

    print(f"{video.name}")
    print(f"  {width}x{height}  {fps:.0f} fps  {total} frames  {total / fps:.0f}s")
    print(f"  every {every}s (= every {step} frames)")
    print(f"  clip name: {name}   <- the group id all frames will share")
    print()

    written = 0
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % step == 0:
            written += 1
            # PNG, not JPEG: the source is already H.264-compressed, and writing
            # JPEG would stack a second generation of loss on top of the camera
            # artifacts we are deliberately trying to keep.
            stem = f"{name}_{written:06d}"
            cv2.imwrite(str(images / f"{stem}.png"), frame)
            if negatives:
                # A deliberate empty-room frame carries an empty label file.
                # Without one it is indistinguishable from a frame somebody
                # forgot to annotate, and the builder drops those on purpose.
                (labels / f"{stem}.txt").write_text("")
            if limit and written >= limit:
                break
        index += 1
    capture.release()
    return written, name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--every", type=float, default=2.0,
                        help="seconds between extracted frames (default: 2.0)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default: <video dir>/<clip>_frames)")
    parser.add_argument("--limit", type=int, default=None, help="stop after N frames")
    parser.add_argument("--negatives", action="store_true",
                        help="also write empty label files - for clips containing NO people")
    args = parser.parse_args()

    if not args.video.is_file():
        raise SystemExit(f"No such video: {args.video}")

    out_dir = args.out or args.video.parent / f"{clip_name(args.video)}_frames"
    written, name = extract(
        args.video, args.every, out_dir, negatives=args.negatives, limit=args.limit
    )

    sample = f"{name}_000001.png"
    ok = grouping.video_group_id(sample) == name and grouping.looks_like_frame(sample)
    print(f"wrote {written} frames -> {out_dir / 'images'}")
    print(f"grouping check: {sample!r} -> {grouping.video_group_id(sample)!r} "
          f"{'OK' if ok else 'BROKEN'}")

    if args.negatives:
        print(f"\nwrote {written} EMPTY label files -> {out_dir / 'labels'}")
        print("Check every frame yourself before trusting these. A single arm, shadow,")
        print("or reflection of a person makes the frame a mislabel, not a negative.")
        print("Then set allow_negatives=True on this source in config.SOURCES.")
    else:
        print("\nNext: annotate in Label Studio, then export YOLO.")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
