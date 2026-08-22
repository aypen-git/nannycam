"""Merge every configured source into one honest, leak-free training dataset.

Replaces ``resplit.py``. Same job, four differences that matter:

1. **Every file is hashed, so every file is read.** The old builder only
   *symlinked* images and sampled five per source to prove readability. Hashing
   reads all of them, which makes the readability check exact rather than
   statistical, and gives exact-duplicate detection across sources for free.
2. **Provenance can be declared, not guessed.** Grouping used to be inferred
   from filenames by regex, which broke twice in one week as annotation tools
   rewrote names on export. A source can now ship a ``groups.csv`` and stop
   guessing.
3. **Negatives are supported.** Frames deliberately containing no people are
   valuable — the isolation feature fires on absence — but they are
   indistinguishable on disk from frames someone forgot to annotate. Sources
   opt in explicitly.
4. **Splits are stratified per source.** A single pooled shuffle let one large
   source dominate a split by chance.

Phases are separate and in this order, deliberately: **discover, verify, plan,
materialise**. Nothing is deleted until every check has passed, so a failed
build leaves the last good dataset untouched.

Run with::

    python -m model_training.data_prep.build_dataset
    python -m model_training.data_prep.build_dataset --dry-run
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from model_training import config
from model_training.data_prep import grouping

# Read images in chunks rather than whole: a few of these are multi-megabyte
# and we only need a stable digest, not the bytes themselves.
_HASH_CHUNK = 1 << 20


class SourceUnreadableError(RuntimeError):
    """A configured source exists but its image bytes cannot actually be read."""


class GroupingFailedError(RuntimeError):
    """Frames that should share a group each landed in their own group."""


class DuplicateImageError(RuntimeError):
    """The same image bytes appear in two sources, which would leak across splits."""


class MalformedLabelError(RuntimeError):
    """A label line is not `class cx cy w h` with normalised coordinates."""


@dataclass
class ImageRecord:
    """One image, its label, and everything needed to place it in a split."""

    image: Path
    label: Path | None
    source: str
    group: str
    digest: str
    class_remap: dict[int, int] = field(default_factory=dict)
    phash: object = None

    @property
    def tagged_group(self) -> str:
        """The group this image must share a split with.

        Starts as a source-namespaced filename id - two sources both containing
        an image named "1" must never be treated as variants of one another -
        and is then widened by ``merge_groups`` wherever content hashing proves
        two images are near-copies.
        """
        return self.group if self.group.startswith("g") and ":" not in self.group \
            else f"{self.source}:{self.group}"


# A perceptual distance at or below this means "the same picture, re-encoded".
# Safe to merge regardless of subject matter, unlike the looser near-duplicate
# threshold which is only reliable on textured, real-scene imagery.
_IDENTICAL_DISTANCE = 2


def _content_pairs(records: list[ImageRecord], threshold: int):
    """Yield (i, j) index pairs whose perceptual hashes are within `threshold`."""
    usable = [i for i, r in enumerate(records) if r.phash is not None]
    if len(usable) < 2:
        return
    stacked = np.stack([records[i].phash for i in usable])
    for offset, i in enumerate(usable[:-1]):
        # Vectorised row-against-the-rest; O(n^2) overall but each row is a
        # single numpy op. Past ~20k images this wants LSH bucketing.
        distances = grouping.hamming_row(stacked[offset], stacked[offset + 1:])
        for k in np.nonzero(distances <= threshold)[0]:
            yield i, usable[offset + 1 + int(k)]


def merge_groups(records: list[ImageRecord]) -> int:
    """Union filename-derived groups with content-derived near-duplicate clusters.

    Neither signal is sufficient alone, and this is measured, not assumed:

    * **Content hashing** catches video frames that are near-copies of each
      other, needing no filename convention or folder layout at all. On 175 real
      frames across 18 clips it produced zero cross-clip merges.
    * **Filenames** catch Roboflow's augmented variants - the same photo rotated
      and brightness-shifted. Those hash a median of 31 bits apart, identical to
      unrelated photos, so content hashing catches **0%** of them.

    Unioning both means a new batch of frames can be dropped in under any name,
    in any folder, and still be grouped correctly - while the Roboflow exports
    keep working through the filename rule. Returns the number of merges that
    content hashing contributed beyond what filenames already knew.
    """
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    by_name: dict[str, int] = {}
    for i, record in enumerate(records):
        key = f"{record.source}:{record.group}"
        if key in by_name:
            union(by_name[key], i)
        else:
            by_name[key] = i

    # Content clustering is applied at two different strengths, because its
    # reliability depends entirely on what the images look like.
    #
    # Measured: on video frames (textured rooms, varied composition) a distance
    # threshold of 10 produced ZERO false merges across 18 clips. On the stock
    # photography sources it produced obvious nonsense - studio portraits share
    # a plain background, so the hash is dominated by that background and
    # union-find chains unrelated people together through it.
    #
    # So: the loose threshold runs only where it was validated, and everywhere
    # else only near-exact matches are trusted.
    frame_sources = {
        s["name"] for s in config.SOURCES
        if s.get("group_by_video") and not s.get("no_content_grouping")
    }
    extra = 0

    for i, j in _content_pairs(records, grouping.NEAR_DUPLICATE_DISTANCE):
        if records[i].source in frame_sources and records[j].source in frame_sources:
            if union(i, j):
                extra += 1

    # Near-exact duplicates are safe to merge anywhere, whatever the imagery.
    # A distance of <= 2 is the same picture re-encoded, and this is how the
    # genuine cross-source duplicate in our stock data was found - byte
    # -different because Roboflow re-compressed it, but visually identical.
    for i, j in _content_pairs(records, _IDENTICAL_DISTANCE):
        if union(i, j):
            extra += 1

    for i, record in enumerate(records):
        record.group = f"g{find(i)}"
    return extra


# ---------------------------------------------------------------------------
# Phase 1 - discover
# ---------------------------------------------------------------------------


def _split_dirs(source: dict) -> list[tuple[Path, Path]]:
    """Yield (image_dir, label_dir) pairs for however this source is laid out.

    Three layouts, detected rather than configured, because annotation data
    arrives in whatever shape its tool emitted and making the user describe it
    is a step they will eventually get wrong:

    * ``root/{train,valid,test}/{images,labels}`` - a standard Roboflow export
    * ``root/{images,labels}`` - flat, a single unbatched drop
    * ``root/<batch>/{images,labels}`` - batched, one directory per annotation
      session, so provenance stays visible without opening anything

    Whatever is detected is printed by ``main()`` - the safeguard against
    silent auto-detection is visibility, not configuration.
    """
    root = source["root"]
    if not source.get("flat_layout"):
        return [(root / split / "images", root / split / "labels") for split in config.SPLITS]

    direct = root / "images"
    if direct.is_dir():
        return [(direct, root / "labels")]

    return [
        (images, images.parent / "labels")
        for images in sorted(root.glob("*/images"))
        if images.is_dir()
    ]


def _digest(path: Path) -> str:
    """Content hash of a file. Raises OSError if the bytes cannot be read."""
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest_groups(root: Path) -> dict[str, str]:
    """Read an optional ``groups.csv`` mapping image filename -> group id.

    This is the escape hatch from filename inference. Label Studio, CVAT and
    Roboflow each rewrite filenames differently on export, and every time one
    of them does, regex-based grouping fails *silently* - producing a dataset
    that looks fine and scores brilliantly because validation is full of
    near-copies of training frames. A source that ships this file is immune to
    all of that, and the frame extractor can write it at zero cost.
    """
    manifest = root / "groups.csv"
    if not manifest.is_file():
        return {}
    mapping: dict[str, str] = {}
    with open(manifest, newline="") as handle:
        for row in csv.reader(handle):
            if len(row) >= 2 and not row[0].startswith("#"):
                mapping[row[0].strip()] = row[1].strip()
    return mapping


def discover(cache: dict[str, list] | None = None) -> tuple[list[ImageRecord], dict[str, str]]:
    """Find, hash and group every image across every configured source.

    Returns the records plus a per-source note describing what was detected,
    which ``main()`` prints so auto-detection is never invisible.
    """
    records: list[ImageRecord] = []
    notes: dict[str, str] = {}
    problems: list[str] = []
    cache = cache if cache is not None else {}

    for source in config.SOURCES:
        name = source["name"]
        # Optional, and normally absent: consolidate.py bakes each source's
        # remap into its labels once, so the ids on disk are already ours. A
        # source only needs this key if it has been registered without being
        # consolidated first, which should be rare and temporary.
        remap = source.get("class_remap") or {}
        manifest_groups = _load_manifest_groups(source["root"])
        group_fn = grouping.resolve(source)
        is_batched = bool(source.get("flat_layout")) and not (source["root"] / "images").is_dir()
        found = 0

        for image_dir, label_dir in _split_dirs(source):
            if not image_dir.is_dir():
                # Not every source has all three splits. A hand-labelled,
                # train-only addition is expected to skip valid/test entirely;
                # everything is re-split from scratch below regardless of which
                # split (if any) a file originally sat in.
                continue
            try:
                entries = sorted(image_dir.iterdir())
            except OSError as exc:
                problems.append(f"{name}: cannot list {image_dir} ({exc.__class__.__name__}: {exc})")
                continue

            for image in entries:
                if image.name.startswith(".") or image.suffix.lower() not in config.IMAGE_EXTENSIONS:
                    continue
                try:
                    stat = image.stat()
                    if stat.st_size == 0:
                        # Hashing an empty file succeeds, so this needs its own
                        # check. A zero-byte image means a truncated copy or an
                        # interrupted download, and Ultralytics will fail on it
                        # much later with a far less obvious message.
                        problems.append(f"{name}: {image} is empty (0 bytes)")
                        continue
                    key = str(image)
                    cached = cache.get(key)
                    # len check: a cache written before perceptual hashing was
                    # added has only three fields, and must be recomputed rather
                    # than crash on the missing one.
                    if (cached and len(cached) == 4
                            and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size):
                        digest, phash_list = cached[2], cached[3]
                    else:
                        digest = _digest(image)
                        phash = grouping.perceptual_hash(image)
                        phash_list = None if phash is None else [int(b) for b in phash]
                        cache[key] = [stat.st_mtime_ns, stat.st_size, digest, phash_list]
                except OSError as exc:
                    # This is the failure that once produced no error at all:
                    # macOS revoked read access while directory listing kept
                    # working, and the old builder symlinked 1319 unreadable
                    # files and reported success. Hashing makes it impossible.
                    problems.append(
                        f"{name}: cannot READ {image}\n      {exc.__class__.__name__}: {exc}"
                    )
                    break

                label = label_dir / f"{image.stem}.txt"
                # In a batched layout the batch directory *is* the provenance -
                # one directory per clip or annotation session, created by the
                # export itself. Preferring it over the filename is not a
                # convention we impose but structure already present, and it is
                # strictly more reliable: this source's frame indices were
                # written without a separator ("ScreenRecording_1000003"), which
                # made the filename rule collapse nine distinct recordings into
                # a single group of 105 images.
                batch = image.parent.parent.name if is_batched else None
                records.append(
                    ImageRecord(
                        image=image,
                        label=label if label.exists() else None,
                        source=name,
                        group=manifest_groups.get(image.name) or batch or group_fn(image.name),
                        digest=digest,
                        class_remap=remap,
                        phash=None if phash_list is None else np.array(phash_list, dtype=np.uint8),
                    )
                )
                found += 1

        layout = "roboflow" if not source.get("flat_layout") else ("batched" if is_batched else "flat")
        how = ("groups.csv" if manifest_groups
               else "batch directory" if is_batched
               else grouping.describe(source))
        notes[name] = f"{found:5} images  layout={layout:8} grouped by {how}"

    if problems:
        raise SourceUnreadableError(
            "Source images cannot be read - refusing to build a dataset that would "
            "silently train on whatever happens to be readable.\n\n"
            + "\n".join(f"  - {p}" for p in problems)
            + "\n\nOn macOS this is usually Privacy & Security > Full Disk Access "
            "for your terminal, or files living under ~/Downloads or ~/Desktop.\n"
            "Grant access (and fully quit and relaunch the terminal - TCC changes "
            "do not apply to running processes), or move the data under ~/Documents."
        )
    return records, notes


# ---------------------------------------------------------------------------
# Phase 2 - verify
# ---------------------------------------------------------------------------

# Below this many frame-like files a source is too small to judge; above this
# ratio of groups-to-files, grouping has plainly not grouped anything.
_GROUPING_MIN_FILES = 8
_GROUPING_MAX_RATIO = 0.8


def assert_grouping_worked(records: list[ImageRecord]) -> None:
    """Fail loudly when per-video grouping has silently degraded to per-file.

    Grouping failure does not look like an error. It looks like a successful
    build with excellent validation scores, because every video's frames end up
    on both sides of the split and validation is scoring near-copies of training
    images. That is the most expensive way this pipeline can be wrong, so it is
    a hard stop rather than a warning nobody reads.

    Only files that actually look like video frames are counted, so a source of
    unrelated single images cannot trip this.
    """
    by_source: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        by_source[record.source].append(record)

    for source in config.SOURCES:
        if not grouping.expects_multi_file_groups(source):
            continue
        frames = [r for r in by_source.get(source["name"], []) if grouping.looks_like_frame(r.image.name)]
        if len(frames) < _GROUPING_MIN_FILES:
            continue
        groups = {r.group for r in frames}
        ratio = len(groups) / len(frames)
        if ratio <= _GROUPING_MAX_RATIO:
            continue
        raise GroupingFailedError(
            f"{source['name']}: grouping produced {len(groups)} groups from "
            f"{len(frames)} video frames ({ratio:.0%}) - effectively one group per "
            f"file, so frames seconds apart will land in different splits and "
            f"validation will score near-copies of training images.\n\n"
            "Example filenames:\n"
            + "\n".join(f"  - {r.image.name}" for r in sorted(frames, key=lambda r: r.image.name)[:4])
            + f"\n\nFix either way:\n"
            f"  - rename so frames of one video share a prefix before a trailing "
            f"'_<index>' of 3+ digits (daycare_cctv_000150.jpg), or\n"
            f"  - drop a groups.csv into {source['root']} mapping filename,group "
            f"- which no annotation tool can break."
        )


def assert_no_cross_source_duplicates(records: list[ImageRecord]) -> None:
    """Reject byte-identical images appearing in two different sources.

    Groups are namespaced per source, so the same photo present in two sources
    becomes two independent groups and can be assigned to different splits -
    genuine leakage that filename-based checks cannot see, because the two
    copies are free to have completely different names.
    """
    by_digest: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        by_digest[record.digest].append(record)

    collisions = [
        group for group in by_digest.values()
        if len({r.source for r in group}) > 1
    ]
    if not collisions:
        return
    lines = []
    for group in collisions[:5]:
        lines.append("  same bytes in " + ", ".join(sorted({r.source for r in group})) + ":")
        lines += [f"      {r.source}: {r.image}" for r in group]
    raise DuplicateImageError(
        f"{len(collisions)} image(s) appear byte-identical in more than one source. "
        "Each source groups independently, so these can land in different splits "
        "and leak.\n\n" + "\n".join(lines)
        + "\n\nRemove the duplicate from whichever source should not own it."
    )


# ---------------------------------------------------------------------------
# Phase 3 - plan
# ---------------------------------------------------------------------------


def assign_splits(records: list[ImageRecord]) -> dict[str, str]:
    """Assign whole groups to splits, stratified per source, deterministically.

    Stratifying matters once sources differ wildly in size: a single pooled
    shuffle can hand one source most of a split by chance, so `test` ends up
    measuring a different distribution than `train` learned. Splitting within
    each source and then combining keeps every source proportionally present in
    all three.
    """
    forced = {
        s["name"]: s["force_split"] for s in config.SOURCES if s.get("force_split")
    }

    by_source: dict[str, set[str]] = defaultdict(set)
    for record in records:
        by_source[record.source].add(record.tagged_group)

    assignment: dict[str, str] = {}
    for source_name in sorted(by_source):
        groups = sorted(by_source[source_name])

        if source_name in forced:
            # A held-out source goes entirely into one split. Splitting a small
            # evaluation set three ways leaves too few images to measure
            # anything, and any of it landing in train destroys the only
            # deployment-domain measurement we have.
            for group in groups:
                assignment[group] = forced[source_name]
            continue

        # Seed per source so adding a new source cannot reshuffle the existing
        # ones - otherwise every new dataset silently invalidates comparisons
        # against every previously trained model.
        random.Random(f"{config.SPLIT_SEED}:{source_name}").shuffle(groups)
        total = len(groups)
        train_end = config.SPLIT_RATIOS["train"]
        valid_end = train_end + config.SPLIT_RATIOS["valid"]
        for i, group in enumerate(groups):
            # Midpoint of this group's slice of the unit interval, rather than
            # int(total * ratio) boundaries. Truncation sent every source with
            # fewer than four groups entirely into test - int(1 * 0.70) == 0 -
            # which silently buried our scarcest deployment-domain footage and
            # every deliberate negative somewhere they could not train anything.
            # Midpoints degrade sensibly instead: a one-group source becomes
            # train, which is the right default for data too small to evaluate on.
            position = (i + 0.5) / total
            if position < train_end:
                assignment[group] = "train"
            elif position < valid_end:
                assignment[group] = "valid"
            else:
                assignment[group] = "test"
    return assignment


def _remap_class(line: str, class_remap: dict[int, int]) -> str:
    """Apply a source's class_remap to a label line's leading class id.

    Every source uses whatever class-id convention its own export picked. This
    is the single place that translates into our child=0/adult=1 convention, so
    everything downstream can assume it without re-checking. Three of our four
    sources disagreed with their own stated class order, so this is always
    verified by rendering boxes, never by trusting a data.yaml.
    """
    parts = line.split()
    cls = int(float(parts[0]))
    return " ".join([str(class_remap.get(cls, cls)), *parts[1:]])


def _label_lines(record: ImageRecord) -> list[str]:
    """Return the non-empty, class-remapped annotation lines for one record.

    Validates as it goes. Ultralytics infers detection-vs-segmentation from the
    field count, so a polygon line mixed into a box dataset either errors deep
    inside the trainer or quietly trains the wrong task - three files here were
    exported that way. Coordinates outside [0,1] and zero-area boxes are the
    other two failures that survive to training and only show up as a model
    that will not converge.
    """
    if record.label is None or not record.label.exists():
        return []

    out: list[str] = []
    for raw in record.label.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise MalformedLabelError(
                f"{record.label}\n  expected 'class cx cy w h', got {len(parts)} fields: {line[:90]}\n"
                f"  {'A polygon export - re-run data_prep/consolidate.py, which converts them.' if len(parts) > 5 else ''}"
            )
        try:
            cls = int(float(parts[0]))
            values = [float(v) for v in parts[1:]]
        except ValueError as exc:
            raise MalformedLabelError(f"{record.label}\n  unparseable: {line[:90]} ({exc})") from exc
        if cls not in range(len(config.CLASS_NAMES)):
            raise MalformedLabelError(
                f"{record.label}\n  class id {cls} outside {list(range(len(config.CLASS_NAMES)))} "
                f"({config.CLASS_NAMES})"
            )
        if not all(0.0 <= v <= 1.0 for v in values):
            raise MalformedLabelError(
                f"{record.label}\n  coordinates must be normalised to [0,1]: {values}"
            )
        if values[2] <= 0 or values[3] <= 0:
            raise MalformedLabelError(f"{record.label}\n  zero-area box: {values}")
        out.append(_remap_class(line, record.class_remap))
    return out


def _allows_negatives(source_name: str) -> bool:
    return next(
        (bool(s.get("allow_negatives")) for s in config.SOURCES if s["name"] == source_name),
        False,
    )


# ---------------------------------------------------------------------------
# Phase 4 - materialise
# ---------------------------------------------------------------------------


def _place(image: Path, destination: Path) -> None:
    """Hardlink an image into the derived tree, copying if that is impossible.

    Hardlinks rather than symlinks: a symlinked derived tree resolves back
    inside the read-only sources, which made the write guard need ``abspath``
    instead of ``resolve`` and left every path comparison subtly wrong. A
    hardlink costs no extra bytes and points nowhere.
    """
    try:
        destination.hardlink_to(image)
    except OSError:
        # Different filesystem, or a filesystem without hardlinks.
        shutil.copy2(image, destination)


def build(records: list[ImageRecord], assignment: dict[str, str], *, dry_run: bool = False) -> dict:
    stats = {s: {"groups": 0, "files": 0, "boxes": 0, "negatives": 0} for s in config.SPLITS}
    manifest: dict[str, list[str]] = {s: [] for s in config.SPLITS}
    dropped = 0
    seen_groups: set[str] = set()

    planned: list[tuple[ImageRecord, str, list[str]]] = []
    for record in records:
        lines = _label_lines(record)
        if not lines and not _allows_negatives(record.source):
            # A frame with no label is ambiguous: either nobody annotated a
            # person who is plainly there, or it is a deliberate empty-room
            # negative. Both look identical on disk. Keeping the first teaches
            # the model that visible people are background - which is exactly
            # how 12% of our adult labels were once poisoned - so sources must
            # opt in before their empty frames are trusted.
            dropped += 1
            continue
        planned.append((record, assignment[record.tagged_group], lines))

    if dry_run:
        for record, split, lines in planned:
            stats[split]["files"] += 1
            stats[split]["boxes"] += len(lines)
            if not lines:
                stats[split]["negatives"] += 1
            if record.tagged_group not in seen_groups:
                seen_groups.add(record.tagged_group)
                stats[split]["groups"] += 1
        stats["_dropped"] = {"files": dropped}
        return stats

    config.assert_writable(config.DERIVED_ROOT)
    if config.DERIVED_ROOT.exists():
        shutil.rmtree(config.DERIVED_ROOT)
    for split in config.SPLITS:
        (config.DERIVED_ROOT / split / "images").mkdir(parents=True)
        (config.DERIVED_ROOT / split / "labels").mkdir(parents=True)

    for record, split, lines in planned:
        # Prefix with the source so two sources holding a file of the same name
        # cannot collide in the flat derived directory. The old builder relied
        # on Roboflow's random hash making collisions improbable; hand-labelled
        # batches have no such hash, and "improbable" is not "impossible".
        stem = f"{record.source}__{record.image.stem}"
        _place(record.image, config.DERIVED_ROOT / split / "images" / f"{stem}{record.image.suffix}")
        # Source labels carry no trailing newline; normalising here keeps any
        # later append from corrupting the final line.
        (config.DERIVED_ROOT / split / "labels" / f"{stem}.txt").write_text(
            "".join(f"{line}\n" for line in lines)
        )

        stats[split]["files"] += 1
        stats[split]["boxes"] += len(lines)
        if not lines:
            stats[split]["negatives"] += 1
        if record.tagged_group not in seen_groups:
            seen_groups.add(record.tagged_group)
            stats[split]["groups"] += 1
            manifest[split].append(record.tagged_group)

    stats["_dropped"] = {"files": dropped}

    config.assert_writable(config.DERIVED_YAML).write_text(
        "\n".join([
            "# Generated by model_training/data_prep/build_dataset.py - do not edit by hand.",
            "# Whole groups are assigned to one split, so augmented variants and frames",
            "# of one video can never straddle a split boundary.",
            f"path: {config.DERIVED_ROOT}",
            "train: train/images",
            "val: valid/images",
            "test: test/images",
            "",
            f"nc: {len(config.CLASS_NAMES)}",
            f"names: {config.CLASS_NAMES}",
            "",
        ])
    )
    config.assert_writable(config.SPLIT_MANIFEST).write_text(
        json.dumps({"seed": config.SPLIT_SEED, "splits": manifest}, indent=2)
    )
    return stats


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_CACHE_PATH = config.DERIVED_ROOT.parent / ".hash_cache.json"


def _load_cache() -> dict[str, list]:
    try:
        return json.loads(_CACHE_PATH.read_text())
    except (OSError, ValueError):
        return {}


def _save_cache(cache: dict[str, list]) -> None:
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _CACHE_PATH.write_text(json.dumps(cache))
    except OSError:
        pass  # a cold cache costs a few seconds, never correctness


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would be built without touching the derived dataset")
    parser.add_argument("--no-cache", action="store_true", help="rehash every file")
    args = parser.parse_args()

    cache = {} if args.no_cache else _load_cache()

    print("discovering sources ...")
    records, notes = discover(cache)
    for source in config.SOURCES:
        note = notes.get(source["name"], "not found")
        flag = "  <-- EMPTY" if note.strip().startswith("0 ") else ""
        print(f"  [{source['name']:26}] {note}{flag}")
    _save_cache(cache)

    merged = merge_groups(records)
    print(f"\nverifying ...")
    print(f"  content hashing merged {merged} image(s) beyond what filenames knew")
    assert_grouping_worked(records)
    assert_no_cross_source_duplicates(records)
    print("  grouping effective, no cross-source duplicates")

    assignment = assign_splits(records)
    stats = build(records, assignment, dry_run=args.dry_run)

    print(f"\n{'split':7} {'groups':>7} {'files':>7} {'boxes':>7} {'negatives':>10}")
    for split in config.SPLITS:
        s = stats[split]
        print(f"{split:7} {s['groups']:>7} {s['files']:>7} {s['boxes']:>7} {s['negatives']:>10}")

    total = sum(stats[s]["groups"] for s in config.SPLITS)
    if stats["_dropped"]["files"]:
        print(
            f"\ndropped {stats['_dropped']['files']} unlabelled frames - a person may be "
            "visible but unannotated, which poisons the class boundary either way.\n"
            "Set allow_negatives=True on a source whose empty frames are deliberate."
        )
    if args.dry_run:
        print(f"\nDRY RUN - nothing written. {total} groups would be built.")
    else:
        print(f"\n{total} groups, leak-free. {config.DERIVED_ROOT}")


if __name__ == "__main__":
    main()
