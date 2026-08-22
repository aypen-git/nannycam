"""Parsing, validating and normalising YOLO label files.

Kept separate from any UI so it can be tested directly. This is the code path
that decides what actually lands in the training set, and the failure it exists
to prevent is silent: a label with the classes inverted, or coordinates in
pixels instead of normalised units, trains a subtly wrong model without ever
raising an error.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from model_training import config

# Box tuple: (class_id, centre_x, centre_y, width, height), all normalised 0-1.
Box = tuple[int, float, float, float, float]

_CHILD_BGR = (80, 220, 80)
_ADULT_BGR = (200, 60, 220)


def parse_label(text: str) -> tuple[list[Box], list[str]]:
    """Parse YOLO label text into (boxes, errors).

    Every field is validated rather than trusted: malformed rows are reported
    individually so a single bad line doesn't silently discard a whole file.
    """
    boxes: list[Box] = []
    errors: list[str] = []

    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"line {lineno}: expected 5 values, got {len(parts)}")
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, bw, bh = (float(p) for p in parts[1:])
        except ValueError:
            errors.append(f"line {lineno}: could not parse numbers")
            continue
        if cls not in (config.CHILD_ID, config.ADULT_ID):
            errors.append(f"line {lineno}: class id {cls} is not 0 or 1")
            continue
        if not all(0.0 <= v <= 1.0 for v in (cx, cy, bw, bh)):
            errors.append(
                f"line {lineno}: coordinates must be normalised 0-1 "
                f"(got {cx}, {cy}, {bw}, {bh}) - pixel coordinates are the usual cause"
            )
            continue
        if bw <= 0 or bh <= 0:
            errors.append(f"line {lineno}: width and height must be positive")
            continue
        boxes.append((cls, cx, cy, bw, bh))

    if not boxes and not errors:
        errors.append(
            "no boxes found - an empty label teaches the model that a visible "
            "person is background"
        )
    return boxes, errors


def to_our_convention(boxes: list[Box], source_is_adult_zero: bool) -> list[Box]:
    """Normalise incoming class ids to our child=0 / adult=1 convention.

    Every dataset taken in so far has used 0=adult, and one shipped a data.yaml
    that contradicted its own label files - hence normalising once, on the way
    in, rather than carrying per-source conventions downstream.
    """
    if not source_is_adult_zero:
        return list(boxes)
    return [
        (config.ADULT_ID if cls == 0 else config.CHILD_ID, cx, cy, bw, bh)
        for cls, cx, cy, bw, bh in boxes
    ]


def format_label(boxes: list[Box]) -> str:
    """Serialise boxes back to YOLO text, one box per line with a trailing newline."""
    return "".join(
        f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for cls, cx, cy, bw, bh in boxes
    )


def safe_stem(name: str) -> str:
    """Return a filesystem- and grouping-safe stem for an uploaded filename.

    Spaces and unicode lookalikes in filenames have already caused real bugs in
    this project (a narrow no-break space in screenshot names broke shell
    globbing), so uploads are normalised on the way in.
    """
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem)
    # Also strip leading/trailing dots: "." and ".." are special directory
    # entries, and a leading dot would hide the file from the glob that scans
    # this source, silently dropping it from training.
    stem = stem.strip("._-")
    return stem or "upload"


def render_boxes(image_bgr: np.ndarray, boxes: list[Box]) -> np.ndarray:
    """Draw boxes labelled with OUR class names, for confirm-before-save previews."""
    import cv2

    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]
    for cls, cx, cy, bw, bh in boxes:
        x1, y1 = int((cx - bw / 2) * width), int((cy - bh / 2) * height)
        x2, y2 = int((cx + bw / 2) * width), int((cy + bh / 2) * height)
        colour = _CHILD_BGR if cls == config.CHILD_ID else _ADULT_BGR
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 3)
        cv2.putText(canvas, config.CLASS_NAMES[cls], (x1, max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    return canvas
