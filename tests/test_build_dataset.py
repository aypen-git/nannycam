"""Tests for the dataset builder's guards.

Every check here is regression cover for a failure that once produced *no
error at all* - the builder reported success and training silently used the
wrong data. That is the failure mode this module is built to make impossible,
so these tests matter more than their line count suggests.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from model_training import config
from model_training.data_prep import build_dataset, grouping


def _make_source(
    root: Path,
    name: str,
    filenames: list[str] | None = None,
    *,
    readable: bool = True,
    labelled: bool = True,
    group_by_video: bool = False,
    allow_negatives: bool = False,
    content: bytes | None = None,
) -> dict:
    images, labels = root / "images", root / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    for filename in filenames if filenames is not None else [f"frame_{i:06d}.jpg" for i in range(3)]:
        image = images / filename
        # Content need not be a valid JPEG: the guard checks that bytes can be
        # read at all, which is the thing that actually failed in production.
        image.write_bytes(content if content is not None else b"\xff\xd8\xff" + filename.encode())
        (labels / f"{Path(filename).stem}.txt").write_text(
            "0 0.5 0.5 0.2 0.4\n" if labelled else ""
        )
        if not readable:
            os.chmod(image, 0o000)
    return {
        "name": name,
        "root": root,
        "class_remap": {},
        "flat_layout": True,
        "group_by_video": group_by_video,
        "allow_negatives": allow_negatives,
    }


def _restore(root: Path) -> None:
    for path in (root / "images").iterdir():
        os.chmod(path, 0o644)


# --- readability -----------------------------------------------------------


def test_readable_source_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "SOURCES", [_make_source(tmp_path / "good", "good_source")])
    records, notes = build_dataset.discover()
    assert len(records) == 3
    assert "3 images" in notes["good_source"]


def test_unreadable_source_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The core regression: listable directory, unreadable files."""
    monkeypatch.setattr(config, "SOURCES", [_make_source(tmp_path / "bad", "bad", readable=False)])
    try:
        with pytest.raises(build_dataset.SourceUnreadableError, match="cannot READ"):
            build_dataset.discover()
    finally:
        _restore(tmp_path / "bad")


def test_error_names_the_offending_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good = _make_source(tmp_path / "g", "good_source")
    bad = _make_source(tmp_path / "b", "bad_source", readable=False)
    monkeypatch.setattr(config, "SOURCES", [good, bad])
    try:
        with pytest.raises(build_dataset.SourceUnreadableError) as excinfo:
            build_dataset.discover()
        assert "bad_source" in str(excinfo.value)
    finally:
        _restore(tmp_path / "b")


def test_empty_source_is_allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """user_uploads starts empty; that is legitimate, not an error."""
    monkeypatch.setattr(config, "SOURCES", [_make_source(tmp_path / "e", "empty", filenames=[])])
    records, _ = build_dataset.discover()
    assert records == []


def test_zero_byte_image_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hashing an empty file succeeds, so size needs its own check."""
    source = _make_source(tmp_path / "z", "zero", filenames=["a.jpg"], content=b"")
    monkeypatch.setattr(config, "SOURCES", [source])
    with pytest.raises(build_dataset.SourceUnreadableError, match="0 bytes"):
        build_dataset.discover()


def test_missing_directory_is_not_fatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = {"name": "absent", "root": tmp_path / "nope", "class_remap": {}, "flat_layout": True}
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    assert records == []


def test_discovery_failure_cannot_destroy_previous_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreadable source must not cost us the last good derived dataset.

    Enforced structurally rather than by ordering: ``build`` cannot be called
    without records, and records only exist once ``discover`` has returned.
    """
    monkeypatch.setattr(config, "SOURCES", [_make_source(tmp_path / "bad", "bad", readable=False)])
    derived = tmp_path / "derived"
    (derived / "train" / "labels").mkdir(parents=True)
    sentinel = derived / "train" / "labels" / "existing.txt"
    sentinel.write_text("0 0.5 0.5 0.2 0.4\n")
    monkeypatch.setattr(config, "DERIVED_ROOT", derived)
    try:
        with pytest.raises(build_dataset.SourceUnreadableError):
            build_dataset.discover()
        assert sentinel.exists(), "previous derived dataset was destroyed before the guard fired"
    finally:
        _restore(tmp_path / "bad")


# --- grouping --------------------------------------------------------------


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("daycare_cctv_000150.jpg", "daycare_cctv"),
        # Label Studio prefixes uploads with a per-file hash.
        ("a1b2c3d4-daycare_cctv_000150.jpg", "daycare_cctv"),
        ("Holding_positions_360P_000150.jpg", "Holding_positions_360P"),
        # Two digits is not a frame index - an ordinary name must survive.
        ("clip_12.jpg", "clip_12"),
        ("10011_jpg.rf.3IhLZZbGlBWwaOxHBBo1.jpg", "10011"),
    ],
)
def test_video_group_id(filename: str, expected: str) -> None:
    assert grouping.video_group_id(filename) == expected


def test_looks_like_frame_is_unanchored() -> None:
    """Must still recognise a frame when a tool appended text after the index.

    An anchored check would be blind to exactly the manglings the degradation
    guard exists to catch.
    """
    assert grouping.looks_like_frame("clip_000150_abc123.jpg")
    assert not grouping.looks_like_frame("portrait.jpg")


def test_grouping_degradation_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One group per frame means grouping has silently stopped working."""
    names = [f"task{i}-clip_{i:06d}.jpg" for i in range(12)]
    source = _make_source(tmp_path / "ls", "mangled", filenames=names, group_by_video=True)
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    with pytest.raises(build_dataset.GroupingFailedError, match="one group per file"):
        build_dataset.assert_grouping_worked(records)


def test_grouping_ok_when_frames_share_a_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = [f"clip_{i:06d}.jpg" for i in range(12)]
    source = _make_source(tmp_path / "ok", "clean", filenames=names, group_by_video=True)
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    build_dataset.assert_grouping_worked(records)  # must not raise


def test_groups_csv_overrides_filename_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The escape hatch: declared provenance beats anything a tool did to names."""
    names = [f"task{i}-clip_{i:06d}.jpg" for i in range(12)]
    root = tmp_path / "declared"
    source = _make_source(root, "declared", filenames=names, group_by_video=True)
    (root / "groups.csv").write_text("\n".join(f"{n},one_video" for n in names))
    monkeypatch.setattr(config, "SOURCES", [source])
    records, notes = build_dataset.discover()
    assert {r.group for r in records} == {"one_video"}
    assert "groups.csv" in notes["declared"]
    build_dataset.assert_grouping_worked(records)  # must not raise


def test_non_frame_source_does_not_trip_the_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unrelated single images legitimately produce one group each."""
    names = [f"upload_{c}.jpg" for c in "abcdefghijkl"]
    source = _make_source(tmp_path / "u", "uploads", filenames=names, group_by_video=True)
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    build_dataset.assert_grouping_worked(records)  # must not raise


# --- duplicates ------------------------------------------------------------


def test_cross_source_duplicate_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same photo in two sources becomes two groups and can leak."""
    a = _make_source(tmp_path / "a", "source_a", filenames=["x.jpg"], content=b"identical-bytes")
    b = _make_source(tmp_path / "b", "source_b", filenames=["differently_named.jpg"],
                     content=b"identical-bytes")
    monkeypatch.setattr(config, "SOURCES", [a, b])
    records, _ = build_dataset.discover()
    with pytest.raises(build_dataset.DuplicateImageError, match="source_a"):
        build_dataset.assert_no_cross_source_duplicates(records)


def test_duplicates_within_one_source_are_fine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Roboflow augmentation legitimately repeats bytes inside one source."""
    source = _make_source(tmp_path / "a", "one", filenames=["x.jpg", "y.jpg"], content=b"same")
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    build_dataset.assert_no_cross_source_duplicates(records)  # must not raise


# --- negatives -------------------------------------------------------------


def test_unlabelled_frames_are_dropped_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty label is ambiguous, and guessing once poisoned 12% of our labels."""
    source = _make_source(tmp_path / "n", "unlabelled", labelled=False)
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    stats = build_dataset.build(records, build_dataset.assign_splits(records), dry_run=True)
    assert stats["_dropped"]["files"] == 3
    assert sum(stats[s]["files"] for s in config.SPLITS) == 0


def test_negatives_are_kept_when_the_source_opts_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deliberate empty-room frames are training signal for the isolation feature."""
    source = _make_source(tmp_path / "n", "negatives", labelled=False, allow_negatives=True)
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    stats = build_dataset.build(records, build_dataset.assign_splits(records), dry_run=True)
    assert stats["_dropped"]["files"] == 0
    assert sum(stats[s]["negatives"] for s in config.SPLITS) == 3


# --- splitting -------------------------------------------------------------


def test_a_group_never_straddles_a_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole point: every frame of one video lands in exactly one split."""
    names = [f"clip{v}_{i:06d}.jpg" for v in range(10) for i in range(5)]
    source = _make_source(tmp_path / "v", "videos", filenames=names, group_by_video=True)
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    assignment = build_dataset.assign_splits(records)
    per_group = {}
    for record in records:
        per_group.setdefault(record.group, set()).add(assignment[record.tagged_group])
    assert all(len(splits) == 1 for splits in per_group.values())


def test_split_assignment_is_deterministic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    names = [f"clip{v}_{i:06d}.jpg" for v in range(10) for i in range(3)]
    source = _make_source(tmp_path / "v", "videos", filenames=names, group_by_video=True)
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    assert build_dataset.assign_splits(records) == build_dataset.assign_splits(records)


def test_adding_a_source_does_not_reshuffle_existing_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Otherwise every new dataset invalidates comparison with past models."""
    names = [f"clip{v}_{i:06d}.jpg" for v in range(10) for i in range(3)]
    first = _make_source(tmp_path / "one", "one", filenames=names, group_by_video=True)
    monkeypatch.setattr(config, "SOURCES", [first])
    records, _ = build_dataset.discover()
    before = build_dataset.assign_splits(records)

    second = _make_source(tmp_path / "two", "two", filenames=[f"other_{i:06d}.jpg" for i in range(9)],
                          group_by_video=True)
    monkeypatch.setattr(config, "SOURCES", [first, second])
    records, _ = build_dataset.discover()
    after = build_dataset.assign_splits(records)

    assert all(after[group] == split for group, split in before.items())


def test_every_source_is_represented_in_every_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stratification: a pooled shuffle could hand one split to a single source."""
    big = _make_source(tmp_path / "big", "big",
                       filenames=[f"b{v}_{i:06d}.jpg" for v in range(40) for i in range(2)],
                       group_by_video=True)
    small = _make_source(tmp_path / "small", "small",
                         filenames=[f"s{v}_{i:06d}.jpg" for v in range(20) for i in range(2)],
                         group_by_video=True)
    monkeypatch.setattr(config, "SOURCES", [big, small])
    records, _ = build_dataset.discover()
    assignment = build_dataset.assign_splits(records)
    for split in config.SPLITS:
        sources = {g.split(":")[0] for g, s in assignment.items() if s == split}
        assert sources == {"big", "small"}, f"{split} is missing a source: {sources}"


# --- content-based grouping ------------------------------------------------
#
# Two tiers, because perceptual hashing's reliability depends on the imagery.
# Measured on real data: a loose threshold works perfectly on video frames and
# produces obvious false merges on studio photography, where a shared plain
# background dominates the hash.


def _gradient(seed: int, w: int = 64, h: int = 64):
    """A distinctive, textured image - stands in for a real scene."""
    import numpy as np
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (h, w, 3), dtype="uint8")


def _write(path: Path, array) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), array)


def _source_from_images(root: Path, name: str, images: dict, **kw) -> dict:
    for stem, arr in images.items():
        _write(root / "images" / f"{stem}.png", arr)
        (root / "labels").mkdir(parents=True, exist_ok=True)
        (root / "labels" / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    return {"name": name, "root": root, "class_remap": {}, "flat_layout": True, **kw}


def test_near_identical_images_merge_across_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same photo re-encoded into two sources must share a split.

    Byte digests cannot see this - a re-compressed copy has different bytes.
    Found twice in the real dataset, including one stock photo present in two
    Roboflow exports with a watermark difference.
    """
    same = _gradient(1)
    a = _source_from_images(tmp_path / "a", "src_a", {"x": same}, group_by_video=True)
    b = _source_from_images(tmp_path / "b", "src_b", {"y": same}, group_by_video=True)
    monkeypatch.setattr(config, "SOURCES", [a, b])
    records, _ = build_dataset.discover()
    build_dataset.merge_groups(records)
    assert len({r.tagged_group for r in records}) == 1, "identical images landed in different groups"


def test_unrelated_images_are_not_merged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _source_from_images(
        tmp_path / "a", "src", {f"i{i}": _gradient(i) for i in range(6)}, group_by_video=True
    )
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    build_dataset.merge_groups(records)
    assert len({r.tagged_group for r in records}) == 6


def _near_variant(array, sigma: float = 10.0, seed: int = 99):
    """A copy at perceptual distance ~6: inside the loose threshold, outside exact.

    Calibrated empirically - this is the band where the two tiers disagree,
    which is precisely the behaviour under test.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    return np.clip(array.astype(int) + rng.normal(0, sigma, array.shape), 0, 255).astype("uint8")


def test_near_duplicates_merge_within_a_frame_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Consecutive video frames are near-copies and must share a split."""
    base = _gradient(3)
    source = _source_from_images(
        tmp_path / "clip", "clip",
        {"a": base, "b": _near_variant(base)},
        group_by_video=True,
    )
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    build_dataset.merge_groups(records)
    assert len({r.tagged_group for r in records}) == 1


def test_loose_threshold_is_not_applied_to_non_frame_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: the loose threshold falsely merged unrelated stock photos.

    Studio portraits share a plain background, so the hash is dominated by it
    and union-find chained unrelated people together - blonde woman with young
    girl, boy with backpack with crying toddler. The loose threshold is only
    trusted on sources declaring group_by_video, where it was measured to
    produce zero false merges across 18 real clips.
    """
    base = _gradient(4)
    source = _source_from_images(
        tmp_path / "stock", "stock",
        {"a": base, "b": _near_variant(base)},   # same distance as the test above
    )  # no group_by_video
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    build_dataset.merge_groups(records)
    groups = {r.tagged_group for r in records}
    assert len(groups) == 2, f"loose threshold leaked into a non-frame source: {len(groups)} group(s)"


def test_tiny_source_goes_to_train_not_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: int(1 * 0.70) == 0 sent every small source entirely to test.

    That silently buried the scarcest deployment-domain footage and every
    deliberate negative in a split where they could not train anything.
    """
    source = _make_source(tmp_path / "tiny", "tiny", filenames=["only_000001.jpg"],
                          group_by_video=True)
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    build_dataset.merge_groups(records)
    assert set(build_dataset.assign_splits(records).values()) == {"train"}


def test_force_split_overrides_everything(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A held-out source must land wholly in its declared split."""
    names = [f"clip{v}_{i:06d}.jpg" for v in range(6) for i in range(3)]
    source = _make_source(tmp_path / "h", "heldout", filenames=names, group_by_video=True)
    source["force_split"] = "test"
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    build_dataset.merge_groups(records)
    assert set(build_dataset.assign_splits(records).values()) == {"test"}


def test_large_source_still_splits_proportionally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The midpoint rule must not distort ratios once a source is big enough."""
    names = [f"clip{v}_{i:06d}.jpg" for v in range(100) for i in range(2)]
    source = _make_source(tmp_path / "big", "big", filenames=names, group_by_video=True)
    monkeypatch.setattr(config, "SOURCES", [source])
    records, _ = build_dataset.discover()
    build_dataset.merge_groups(records)
    counts = {"train": 0, "valid": 0, "test": 0}
    for split in build_dataset.assign_splits(records).values():
        counts[split] += 1
    assert 68 <= counts["train"] <= 72, counts
    assert 13 <= counts["valid"] <= 17, counts
