"""One-time migration: collapse every source into one tree with correct labels.

Until now each source kept its own class-id convention and carried a
``class_remap`` that was applied on every build. That worked, but it meant the
labels sitting on disk were never the truth - you had to know which source a
file came from and mentally apply its remap to read it. Three of our four
original sources disagreed with their own stated class order, so "read the
label file" was genuinely not enough to know what a box meant.

This writes every image and label into a single tree with the remap already
applied, so ``child=0, adult=1`` is true of every label file in it. After this
runs, ``config.SOURCES`` needs no ``class_remap`` at all.

The original sources are left untouched as the archive. This tree is derived
and can be rebuilt from them at any time.

Run with::

    python -m model_training.data_prep.consolidate --dry-run
    python -m model_training.data_prep.consolidate
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

from model_training import config
from model_training.data_prep.build_dataset import _split_dirs

# Where each source lands. Sources that must stay separate downstream - the
# held-out evaluation set, and the negatives whose empty labels are deliberate -
# get their own tree so a single flag can never leak across them.
DESTINATIONS = {
    "negatives_2026_08": "negatives",
    "holdout_scale_far_corner_day": "holdout",
}
DEFAULT_DESTINATION = "dataset"


def destination_root(source_name: str) -> Path:
    return config.DATA_ROOT_EXTERNAL / DESTINATIONS.get(source_name, DEFAULT_DESTINATION)


def _remap_line(line: str, class_remap: dict[int, int]) -> str:
    """Normalise one label line to `class cx cy w h`, applying the class remap.

    Also converts polygon labels to bounding boxes. Label Studio writes a
    polygon whenever the annotator reached for the polygon tool instead of the
    rectangle tool - `class x1 y1 x2 y2 ...` rather than five fields. Three
    files in this dataset came out that way. Ultralytics infers detection vs
    segmentation from the field count, so mixing the two in one dataset either
    errors out or silently trains on the wrong task.
    """
    parts = line.split()
    cls = int(float(parts[0]))
    values = [float(v) for v in parts[1:]]

    if len(values) > 4:
        xs, ys = values[0::2], values[1::2]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        values = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]

    return " ".join([str(class_remap.get(cls, cls)), *(f"{v:.6f}" for v in values)])


def _place(src: Path, dst: Path) -> None:
    """Hardlink if possible, copy otherwise - image bytes are never duplicated."""
    if dst.exists():
        dst.unlink()
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def consolidate(dry_run: bool = False) -> dict:
    stats: dict[str, Counter] = {}

    for source in config.SOURCES:
        name = source["name"]
        remap = source.get("class_remap") or {}
        counter = Counter()
        root = destination_root(name) / name

        # After the migration, config.SOURCES points at these very trees. Running
        # again would read and write the same files, which is at best pointless
        # and at worst destructive. Consolidation is a one-way step: to redo it,
        # repoint SOURCES at the archive under raw/ and annotated/ first.
        if root == source["root"] or root in source["root"].parents:
            raise RuntimeError(
                f"{name} is already consolidated ({source['root']}).\n"
                "Re-running would read and write the same tree. Point SOURCES at the "
                "originals under raw/ or annotated/ if you need to redo this."
            )

        for image_dir, label_dir in _split_dirs(source):
            if not image_dir.is_dir():
                continue
            # Preserve a genuine batch directory (one per clip or annotation
            # session), because the builder groups on it. Do NOT preserve a
            # Roboflow export's train/valid/test directories: those are not
            # batches, they are that export's own split - the leaky one we
            # replaced, where 86% of valid and 98% of test were twins of
            # training images. Splits are recomputed on every build, so carrying
            # the old ones forward only invites someone to mistake them for the
            # real thing.
            batch = (
                image_dir.parent.name
                if source.get("flat_layout") and image_dir.parent != source["root"]
                else None
            )
            out = root / batch if batch else root

            for image in sorted(image_dir.iterdir()):
                if image.name.startswith(".") or image.suffix.lower() not in config.IMAGE_EXTENSIONS:
                    continue
                label = label_dir / f"{image.stem}.txt"
                if not label.exists():
                    counter["missing_label"] += 1
                    continue

                lines = [ln.strip() for ln in label.read_text().splitlines() if ln.strip()]
                remapped = [_remap_line(ln, remap) for ln in lines]
                for ln in remapped:
                    counter[f"class_{ln.split()[0]}"] += 1

                counter["images"] += 1
                if not remapped:
                    counter["empty_labels"] += 1

                if not dry_run:
                    (out / "images").mkdir(parents=True, exist_ok=True)
                    (out / "labels").mkdir(parents=True, exist_ok=True)
                    _place(image, out / "images" / image.name)
                    (out / "labels" / f"{image.stem}.txt").write_text(
                        "".join(f"{ln}\n" for ln in remapped)
                    )
        stats[name] = counter

    if not dry_run:
        for folder in {DEFAULT_DESTINATION, *DESTINATIONS.values()}:
            target = config.DATA_ROOT_EXTERNAL / folder
            if target.is_dir():
                (target / "CLASSES.txt").write_text("\n".join(config.CLASS_NAMES) + "\n")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    stats = consolidate(dry_run=args.dry_run)
    names = config.CLASS_NAMES
    print(f"{'source':32} {'images':>7} {names[0]:>7} {names[1]:>7} {'empty':>6} {'no lbl':>7}  -> tree")
    print("-" * 96)
    totals = Counter()
    for name, c in stats.items():
        totals.update(c)
        print(f"{name:32} {c['images']:>7} {c['class_0']:>7} {c['class_1']:>7} "
              f"{c['empty_labels']:>6} {c['missing_label']:>7}  -> "
              f"{DESTINATIONS.get(name, DEFAULT_DESTINATION)}")
    print("-" * 96)
    print(f"{'TOTAL':32} {totals['images']:>7} {totals['class_0']:>7} {totals['class_1']:>7} "
          f"{totals['empty_labels']:>6} {totals['missing_label']:>7}")
    if args.dry_run:
        print("\nDRY RUN - nothing written.")
    else:
        print(f"\nWritten. Every label in these trees is now {names[0]}=0, {names[1]}=1.")
        print("Original sources untouched - they remain the archive.")


if __name__ == "__main__":
    main()
