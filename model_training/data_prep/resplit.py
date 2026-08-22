"""Stage A - merge one or more sources into one honest, leak-free dataset.

Roboflow exports often duplicate each source image ~3x through augmentation
and then split the *augmented files* at random, which leaks near-duplicates
across train/valid/test and makes held-out metrics meaningless. This module
regroups every augmented variant under its source image and assigns whole
groups to a single split, then materialises a derived dataset - merging
multiple independent sources into one pool first, if more than one is
configured in ``config.SOURCES``.

Each source's base image ids are tagged with its own name before grouping, so
two different sources can never be merged into the same group even if their
raw filenames happen to coincide. Each source also carries its own
``class_remap``, since two Roboflow exports have no reason to agree on which
integer means which class.

* images are **symlinked** per file - no duplication of image bytes
* labels are **copied**, because Ultralytics writes a ``.cache`` scan file
  next to the labels directory, which must never land inside a read-only
  source

Run with::

    python -m model_training.data_prep.resplit
"""

from __future__ import annotations

import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

from model_training import config

# Roboflow encodes filenames as `<id>_<ext>.rf.<hash>.<ext>`, e.g.
# `10011_jpg.rf.3IhLZZbGlBWwaOxHBBo1.jpg`. Both tails must come off to recover
# the source image id that augmented variants share.
_ROBOFLOW_HASH = re.compile(r"\.rf\.[0-9a-zA-Z]+$")
_EXT_TAG = re.compile(r"_(jpg|jpeg|png|bmp|webp)$", re.IGNORECASE)

# One group entry: the image file, its label file (or None if missing), and
# the class_remap belonging to whichever source produced this pair.
_Entry = tuple[Path, "Path | None", dict[int, int]]


# Video-frame exports name files "<video name>_<zero-padded frame index>", so
# stripping the trailing index recovers the video every frame came from.
_FRAME_INDEX = re.compile(r"_\d{3,}$")

# Label Studio stores uploaded files as "<8 hex chars>-<original name>", and the
# hash is per *file*, not per batch. Left in place it makes every frame of one
# video look like a different video, which silently defeats the grouping below.
# The original name survives as a suffix, so stripping the prefix recovers it.
_UPLOAD_HASH = re.compile(r"^[0-9a-f]{8}-")

# Deliberately unanchored, unlike _FRAME_INDEX. The guard below uses this to
# decide "is this file a video frame at all", and it must still say yes when a
# tool has appended something *after* the index (`clip_000150_abc123`). Anchoring
# it would make the guard blind to exactly the manglings it exists to catch.
_LOOKS_LIKE_FRAME = re.compile(r"_\d{3,}")


def base_image_id(filename: str) -> str:
    """Return the source image id shared by all augmented variants of a file."""
    stem = Path(filename).stem
    stem = _UPLOAD_HASH.sub("", stem)
    stem = _ROBOFLOW_HASH.sub("", stem)
    return _EXT_TAG.sub("", stem)


def video_group_id(filename: str) -> str:
    """Return the source video name shared by every frame extracted from it.

    Frames pulled seconds apart from one video are near-duplicates of each
    other. Grouping on the video keeps them all in a single split, so
    validation never scores a frame that is effectively a copy of one the
    model trained on.
    """
    return _FRAME_INDEX.sub("", base_image_id(filename))


def _split_dirs(source: dict) -> list[tuple[Path, Path]]:
    """Yield (image_dir, label_dir) pairs for however this source is laid out.

    Three layouts are supported, detected rather than configured:

    * ``root/{train,valid,test}/{images,labels}`` - a standard Roboflow export
    * ``root/{images,labels}`` - flat, a single unbatched drop
    * ``root/<batch>/{images,labels}`` - batched, one directory per annotation
      session so provenance is visible without opening anything

    Batching matters because annotation arrives in waves. Loose files in one
    directory give no way to tell which session produced what, or which frames
    have already been labelled.
    """
    root = source["root"]
    if not source.get("flat_layout"):
        return [(root / split / "images", root / split / "labels") for split in config.SPLITS]

    direct = root / "images"
    if direct.is_dir():
        return [(direct, root / "labels")]

    # Batched: every immediate subdirectory holding an images/ dir is a batch.
    return [
        (images, images.parent / "labels")
        for images in sorted(root.glob("*/images"))
        if images.is_dir()
    ]


class SourceUnreadableError(RuntimeError):
    """A configured source exists but its image bytes cannot actually be read."""


def assert_sources_readable(sample_per_source: int = 5) -> dict[str, int]:
    """Verify each source's images can be opened, not merely listed.

    This exists because of a failure that produced no error at all: macOS
    revoked this process's access to ~/Downloads and ~/Desktop, and because
    resplit only *symlinks* images (it never opens them), it happily reported
    "908 unique source images, leak-free" while 1302 of 1319 images were
    unreadable. Training would then have silently run on the 17 survivors.

    Listing a directory and reading a file are separately permissioned on
    macOS, so a directory that enumerates fine can still refuse every read -
    which is exactly what happened. Hence sampling real bytes.
    """
    counts: dict[str, int] = {}
    problems: list[str] = []

    for source in config.SOURCES:
        name = source["name"]
        images: list[Path] = []
        for image_dir, _ in _split_dirs(source):
            if not image_dir.is_dir():
                continue
            try:
                images += [
                    p for p in image_dir.iterdir()
                    if p.suffix.lower() in config.IMAGE_EXTENSIONS and not p.name.startswith(".")
                ]
            except OSError as exc:
                problems.append(f"{name}: cannot list {image_dir} ({exc.__class__.__name__}: {exc})")
        counts[name] = len(images)

        if not images:
            # An empty source is legitimate (user_uploads starts empty), so this
            # is not fatal on its own - it is reported by main() instead.
            continue

        # Spread the sample across the listing rather than taking the first few,
        # so a partially-readable source is still caught.
        step = max(1, len(images) // sample_per_source)
        for candidate in images[::step][:sample_per_source]:
            try:
                with open(candidate, "rb") as handle:
                    if not handle.read(64):
                        problems.append(f"{name}: {candidate.name} is empty")
            except OSError as exc:
                problems.append(
                    f"{name}: cannot READ {candidate}\n"
                    f"      {exc.__class__.__name__}: {exc}"
                )
                break  # one failure per source is enough to prove the point

    if problems:
        raise SourceUnreadableError(
            "Source images cannot be read - refusing to build a dataset that would "
            "silently train on whatever happens to be readable.\n\n"
            + "\n".join(f"  - {p}" for p in problems)
            + "\n\nOn macOS this is usually Privacy & Security > Full Disk Access "
            "for your terminal, or files living under ~/Downloads or ~/Desktop.\n"
            "Grant access (and restart the terminal), or move the data under "
            "~/Documents."
        )
    return counts


def _index_sources() -> dict[str, list[_Entry]]:
    """Map source-tagged group id -> (image, label, class_remap) entries.

    Tagging with the source name (`"{source}:{group_id}"`) is what makes
    merging multiple datasets safe: two sources whose raw filenames coincide
    (e.g. both happening to have an image literally named "1") still land in
    distinct groups and can never be treated as variants of the same photo.
    """
    groups: dict[str, list[_Entry]] = defaultdict(list)
    for source in config.SOURCES:
        remap = source["class_remap"]
        group_fn = video_group_id if source.get("group_by_video") else base_image_id
        # Frame-like files and the groups they collapsed into, for the guard
        # below. Only files that actually look like video frames are counted, so
        # a source of unrelated single images (user_uploads) can't trip it.
        frame_like: list[str] = []
        frame_like_groups: set[str] = set()
        for image_dir, label_dir in _split_dirs(source):
            if not image_dir.is_dir():
                # Not every source has all three splits - a hand-labelled,
                # train-only addition is expected to skip valid/test entirely.
                # Every image ends up freshly re-split below regardless of
                # which split (if any) it originally came from.
                continue
            for image in sorted(image_dir.iterdir()):
                if image.name.startswith(".") or image.suffix.lower() not in config.IMAGE_EXTENSIONS:
                    continue
                label = label_dir / f"{image.stem}.txt"
                group_id = group_fn(image.name)
                tagged_id = f"{source['name']}:{group_id}"
                groups[tagged_id].append((image, label if label.exists() else None, remap))
                if source.get("group_by_video") and _LOOKS_LIKE_FRAME.search(base_image_id(image.name)):
                    frame_like.append(image.name)
                    frame_like_groups.add(group_id)
        _assert_grouping_worked(source["name"], frame_like, frame_like_groups)
    return groups


class GroupingFailedError(RuntimeError):
    """Frames that should share a video group each landed in their own group."""


# Below this many frame-like files a source is too small to judge; above this
# ratio of groups-to-files, grouping has plainly not grouped anything.
_GROUPING_MIN_FILES = 8
_GROUPING_MAX_RATIO = 0.8


def _assert_grouping_worked(name: str, frame_like: list[str], group_ids: set[str]) -> None:
    """Fail loudly when per-video grouping has silently degraded to per-file.

    Grouping failure does not look like an error - it looks like a successful
    build with excellent validation scores, because every video's frames end up
    on both sides of the split and validation is scoring near-copies of training
    images. That is the single most expensive way this pipeline can be wrong, so
    it is worth a hard stop rather than a warning nobody reads.

    Filenames are the only signal available, and every annotation tool rewrites
    them differently, so this cannot be fixed once and forgotten - it has to be
    checked on every build.
    """
    if len(frame_like) < _GROUPING_MIN_FILES:
        return
    ratio = len(group_ids) / len(frame_like)
    if ratio <= _GROUPING_MAX_RATIO:
        return
    examples = sorted(frame_like)[:4]
    raise GroupingFailedError(
        f"{name}: per-video grouping produced {len(group_ids)} groups from "
        f"{len(frame_like)} video frames ({ratio:.0%}) - effectively one group "
        f"per file, so frames seconds apart will land in different splits and "
        f"validation will score near-copies of training images.\n\n"
        f"Example filenames:\n"
        + "\n".join(f"  - {n}" for n in examples)
        + "\n\nFrames of one video must share everything before a trailing "
        "'_<index>' of 3+ digits (e.g. daycare_cctv_000150.jpg). An annotation "
        "tool has probably rewritten these on export - rename them back, or add "
        "the new prefix pattern to base_image_id()."
    )


def _assign_splits(base_ids: list[str]) -> dict[str, str]:
    """Assign whole base-image groups to splits, deterministically.

    A single shuffle over the combined pool, not stratified per source - with
    a fixed seed and both sources being a few hundred images, each split ends
    up roughly proportionally represented, but this doesn't guarantee an exact
    per-source ratio in each split.
    """
    shuffled = sorted(base_ids)
    random.Random(config.SPLIT_SEED).shuffle(shuffled)

    total = len(shuffled)
    n_train = int(total * config.SPLIT_RATIOS["train"])
    n_valid = int(total * config.SPLIT_RATIOS["valid"])

    assignment: dict[str, str] = {}
    for i, base in enumerate(shuffled):
        if i < n_train:
            assignment[base] = "train"
        elif i < n_train + n_valid:
            assignment[base] = "valid"
        else:
            assignment[base] = "test"
    return assignment


def _remap_class(line: str, class_remap: dict[int, int]) -> str:
    """Apply a source's class_remap to a label line's leading class id.

    Every source dataset uses whatever class-id convention its own export
    happened to pick. This is the one place that translates into our
    child=0/adult=1 convention, so everything downstream can assume it
    without re-checking.
    """
    parts = line.split()
    cls = int(float(parts[0]))
    remapped = class_remap.get(cls, cls)
    return " ".join([str(remapped), *parts[1:]])


def _read_label_lines(source: Path | None, class_remap: dict[int, int]) -> list[str]:
    """Return the non-empty, class-remapped annotation lines of a source label file."""
    if source is None or not source.exists():
        return []
    return [_remap_class(ln.strip(), class_remap) for ln in source.read_text().splitlines() if ln.strip()]


def build() -> dict:
    config.assert_writable(config.DERIVED_ROOT)
    # Fail before deleting the previous derived dataset: an unreadable source
    # should leave the last good build intact rather than replacing it with a
    # truncated one.
    assert_sources_readable()

    groups = _index_sources()
    assignment = _assign_splits(list(groups))

    if config.DERIVED_ROOT.exists():
        shutil.rmtree(config.DERIVED_ROOT)
    for split in config.SPLITS:
        (config.DERIVED_ROOT / split / "images").mkdir(parents=True)
        (config.DERIVED_ROOT / split / "labels").mkdir(parents=True)

    stats = {s: {"bases": 0, "files": 0, "boxes": 0} for s in config.SPLITS}
    manifest: dict[str, list[str]] = {s: [] for s in config.SPLITS}
    dropped_files = 0
    dropped_bases = 0

    for base, entries in groups.items():
        split = assignment[base]
        kept = 0
        for image, label, class_remap in entries:
            lines = _read_label_lines(label, class_remap)
            if not lines:
                # Frames whose label file is empty still visibly contain a
                # person - the annotation is simply missing. Keeping them harms
                # the model either way: it either learns the wrong class for a
                # box that never got drawn, or learns that a visible person is
                # background. Consistent with the same drop applied in v2.
                dropped_files += 1
                continue

            # image.name alone is the symlink target; two sources landing on
            # the exact same filename would collide here. Roboflow's random
            # hash suffix makes that practically impossible, and if it ever
            # did happen, Path.symlink_to raises FileExistsError rather than
            # silently overwriting - a loud failure, not a silent one.
            link = config.DERIVED_ROOT / split / "images" / image.name
            config.assert_writable(link.parent)
            link.symlink_to(image)

            destination = config.assert_writable(
                config.DERIVED_ROOT / split / "labels" / f"{image.stem}.txt"
            )
            # Source labels carry no trailing newline; normalising it here stops
            # Stage B's appends from corrupting the final line.
            destination.write_text("".join(f"{ln}\n" for ln in lines))

            kept += 1
            stats[split]["files"] += 1
            stats[split]["boxes"] += len(lines)

        if kept:
            stats[split]["bases"] += 1
            manifest[split].append(base)
        else:
            dropped_bases += 1

    stats["_dropped"] = {"files": dropped_files, "bases": dropped_bases}

    config.assert_writable(config.DERIVED_YAML).write_text(
        "\n".join(
            [
                "# Generated by model_training/data_prep/resplit.py - do not edit by hand.",
                "# Splits are grouped by source image id so augmented variants never straddle",
                "# a split boundary, and multiple sources are merged into one pool first.",
                f"path: {config.DERIVED_ROOT}",
                "train: train/images",
                "val: valid/images",
                "test: test/images",
                "",
                f"nc: {len(config.CLASS_NAMES)}",
                f"names: {config.CLASS_NAMES}",
                "",
            ]
        )
    )

    config.assert_writable(config.SPLIT_MANIFEST).write_text(
        json.dumps({"seed": config.SPLIT_SEED, "splits": manifest}, indent=2)
    )
    return stats


def main() -> None:
    print("verifying sources are readable ...")
    counts = assert_sources_readable()
    for source in config.SOURCES:
        name = source["name"]
        n = counts.get(name, 0)
        # Print the count next to each source so a source that has silently
        # dropped to zero (moved, renamed, permissions) is visible at a glance
        # rather than only showing up as a smaller total further down.
        flag = "  <-- EMPTY" if n == 0 else ""
        print(f"  [{name:26}] {n:5} images  {source['root']}{flag}")
    print(f"\nderived: {config.DERIVED_ROOT}\n")
    stats = build()

    print(f"{'split':7} {'unique imgs':>11} {'files':>7} {'boxes':>7}")
    for split in config.SPLITS:
        s = stats[split]
        print(f"{split:7} {s['bases']:>11} {s['files']:>7} {s['boxes']:>7}")

    dropped = stats["_dropped"]
    total_bases = sum(stats[s]["bases"] for s in config.SPLITS)
    print(
        f"\ndropped {dropped['files']} unlabelled frames "
        f"({dropped['bases']} source images lost entirely) - a person is visible in "
        f"them but unannotated, which poisons the child/adult boundary either way."
    )
    print(f"{total_bases} unique source images, leak-free. Manifest: {config.SPLIT_MANIFEST}")


if __name__ == "__main__":
    main()
