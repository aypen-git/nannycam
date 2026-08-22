"""Gate 2 - render pseudo-labels so bad ones can be caught by eye.

Class-balance numbers cannot tell you *whether the adult boxes are actually
adults*. This renders a sample of labelled frames to disk so you can flip
through them and spot the systematic failure that matters most: an unannotated
child boxed as an adult.

Sampling is biased toward frames containing adults, since frames with only
babies are already covered by ground truth and reveal nothing about Stage B.

Run with::

    python -m model_training.gates.gate2_visual_audit
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import cv2

from model_training import config

# BGR. Child green, adult magenta - distinguishable in greyscale print too.
_COLOURS = {config.CHILD_ID: (80, 220, 80), config.ADULT_ID: (200, 60, 220)}


def _load(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5:
            out.append((int(float(parts[0])), *(float(p) for p in parts[1:])))  # type: ignore
    return out


def _render(image_path: Path, boxes, destination: Path) -> bool:
    image = cv2.imread(str(image_path))
    if image is None:
        return False
    h, w = image.shape[:2]
    for cls, cx, cy, bw, bh in boxes:
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        colour = _COLOURS.get(cls, (200, 200, 200))
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
        label = config.CLASS_NAMES[cls] if cls < len(config.CLASS_NAMES) else str(cls)
        cv2.putText(image, label, (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    cv2.imwrite(str(destination), image)
    return True


def main() -> None:
    out_dir = config.assert_writable(config.GATES_ROOT / "gate2_visual_audit")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    candidates = []
    for split in config.SPLITS:
        for label in sorted((config.DERIVED_ROOT / split / "labels").glob("*.txt")):
            boxes = _load(label)
            if not boxes:
                continue
            image_dir = config.DERIVED_ROOT / split / "images"
            matches = [p for p in image_dir.glob(f"{label.stem}.*") if p.suffix.lower() in config.IMAGE_EXTENSIONS]
            if matches:
                candidates.append((split, matches[0], boxes))

    with_adult = [c for c in candidates if any(b[0] == config.ADULT_ID for b in c[2])]
    without = [c for c in candidates if not any(b[0] == config.ADULT_ID for b in c[2])]

    rng = random.Random(config.SPLIT_SEED)
    rng.shuffle(with_adult)
    rng.shuffle(without)

    # Weight the sample toward adult frames - those are the ones Stage B invented
    # and therefore the only ones this audit can actually falsify.
    n_adult = min(len(with_adult), int(config.GATE2_SAMPLE_SIZE * 0.8))
    sample = with_adult[:n_adult] + without[: config.GATE2_SAMPLE_SIZE - n_adult]

    written = 0
    for split, image_path, boxes in sample:
        tag = "adult" if any(b[0] == config.ADULT_ID for b in boxes) else "childonly"
        destination = out_dir / f"{tag}_{split}_{image_path.stem}.jpg"
        if _render(image_path, boxes, destination):
            written += 1

    print("GATE 2 - visual audit of pseudo-labels\n")
    print(f"  labelled frames available : {len(candidates)}")
    print(f"    containing an adult     : {len(with_adult)}")
    print(f"  rendered to disk          : {written}")
    print(f"\n  open: {out_dir}")
    print(
        "\n  What to look for: a box labelled 'adult' drawn around a child.\n"
        "  That is the failure that poisons the child/adult boundary; a few is\n"
        "  tolerable noise, a consistent pattern means raising\n"
        "  MIN_ADULT_HEIGHT_RATIO in config.py and re-running Stage B."
    )


if __name__ == "__main__":
    main()
