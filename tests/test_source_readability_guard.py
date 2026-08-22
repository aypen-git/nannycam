"""Tests for the guard that catches unreadable source images.

Regression cover for a failure that produced no error: macOS revoked read
access to ~/Downloads and ~/Desktop, and because resplit only symlinks images
without opening them, it reported "908 unique source images, leak-free" while
1302 of 1319 were unreadable. Training would have silently used 17 images.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from model_training import config
from model_training.data_prep import resplit


def _make_source(root: Path, name: str, n_images: int = 3, readable: bool = True) -> dict:
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for i in range(n_images):
        image = images / f"frame_{i:06d}.jpg"
        # Content doesn't need to be a valid JPEG - the guard checks that bytes
        # can be read at all, which is the thing that actually failed.
        image.write_bytes(b"\xff\xd8\xff" + b"x" * 128)
        (labels / f"frame_{i:06d}.txt").write_text("0 0.5 0.5 0.2 0.4\n")
        if not readable:
            os.chmod(image, 0o000)
    return {"name": name, "root": root, "class_remap": {}, "flat_layout": True}


def test_readable_source_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _make_source(tmp_path / "good", "good_source")
    monkeypatch.setattr(config, "SOURCES", [source])
    counts = resplit.assert_sources_readable()
    assert counts["good_source"] == 3


def test_unreadable_source_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The core regression: listable directory, unreadable files."""
    source = _make_source(tmp_path / "bad", "bad_source", readable=False)
    monkeypatch.setattr(config, "SOURCES", [source])
    try:
        with pytest.raises(resplit.SourceUnreadableError, match="cannot READ"):
            resplit.assert_sources_readable()
    finally:
        for p in (tmp_path / "bad" / "images").iterdir():
            os.chmod(p, 0o644)


def test_error_names_the_offending_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With several sources configured, the message must identify which failed."""
    good = _make_source(tmp_path / "g", "good_source")
    bad = _make_source(tmp_path / "b", "bad_source", readable=False)
    monkeypatch.setattr(config, "SOURCES", [good, bad])
    try:
        with pytest.raises(resplit.SourceUnreadableError) as excinfo:
            resplit.assert_sources_readable()
        assert "bad_source" in str(excinfo.value)
    finally:
        for p in (tmp_path / "b" / "images").iterdir():
            os.chmod(p, 0o644)


def test_empty_source_is_allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """user_uploads starts empty; that is legitimate, not an error."""
    source = _make_source(tmp_path / "empty", "empty_source", n_images=0)
    monkeypatch.setattr(config, "SOURCES", [source])
    assert resplit.assert_sources_readable()["empty_source"] == 0


def test_zero_byte_image_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _make_source(tmp_path / "z", "zero_source", n_images=1)
    (tmp_path / "z" / "images" / "frame_000000.jpg").write_bytes(b"")
    monkeypatch.setattr(config, "SOURCES", [source])
    with pytest.raises(resplit.SourceUnreadableError, match="is empty"):
        resplit.assert_sources_readable()


def test_missing_directory_is_not_fatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A source whose path does not exist yet should report 0, not crash."""
    source = {"name": "absent", "root": tmp_path / "nope", "class_remap": {}, "flat_layout": True}
    monkeypatch.setattr(config, "SOURCES", [source])
    assert resplit.assert_sources_readable()["absent"] == 0


def test_build_refuses_before_destroying_previous_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreadable source must not cost us the last good derived dataset."""
    source = _make_source(tmp_path / "bad", "bad_source", readable=False)
    derived = tmp_path / "derived"
    (derived / "train" / "labels").mkdir(parents=True)
    sentinel = derived / "train" / "labels" / "existing.txt"
    sentinel.write_text("0 0.5 0.5 0.2 0.4\n")

    monkeypatch.setattr(config, "SOURCES", [source])
    monkeypatch.setattr(config, "DERIVED_ROOT", derived)
    try:
        with pytest.raises(resplit.SourceUnreadableError):
            resplit.build()
        assert sentinel.exists(), "previous derived dataset was destroyed before the guard fired"
    finally:
        for p in (tmp_path / "bad" / "images").iterdir():
            os.chmod(p, 0o644)
