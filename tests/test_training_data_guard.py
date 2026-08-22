"""Tests for the read-only guard around the source annotation datasets.

Each Roboflow export in config.SOURCES is the only copy of its ground-truth
annotations. If these tests stop passing, a pipeline bug can silently destroy
data that cannot be regenerated.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from model_training import config


@pytest.mark.parametrize("source", config.SOURCES, ids=lambda s: s["name"])
def test_writing_into_source_root_is_refused(source: dict) -> None:
    with pytest.raises(RuntimeError, match="read-only source"):
        config.assert_writable(source["root"] / "train" / "labels" / "x.txt")


@pytest.mark.parametrize("source", config.SOURCES, ids=lambda s: s["name"])
def test_source_root_itself_is_refused(source: dict) -> None:
    with pytest.raises(RuntimeError, match="read-only source"):
        config.assert_writable(source["root"])


def test_derived_paths_are_allowed() -> None:
    target = config.DERIVED_ROOT / "train" / "labels" / "x.txt"
    assert config.assert_writable(target) == Path(str(target))


@pytest.mark.parametrize("source", config.SOURCES, ids=lambda s: s["name"])
def test_relative_traversal_into_source_is_refused(source: dict) -> None:
    """A path that only resolves into the source after normalisation."""
    sneaky = source["root"] / "train" / ".." / "valid" / "labels"
    with pytest.raises(RuntimeError, match="read-only source"):
        config.assert_writable(sneaky)


def test_guard_does_not_follow_symlinks_out_of_derived(tmp_path: Path) -> None:
    """Derived images are symlinks into a source; that must stay writable-adjacent.

    ``assert_writable`` deliberately uses abspath rather than resolve. Resolving
    would make every legitimate derived image path look like a source write and
    break the pipeline it is meant to protect.
    """
    link = tmp_path / "image.jpg"
    link.symlink_to(config.SOURCES[0]["root"] / "train" / "images")
    assert config.assert_writable(link) == Path(str(link))


def test_sources_have_no_duplicate_names() -> None:
    """_index_sources() tags groups by source name; a collision would silently merge two sources."""
    names = [s["name"] for s in config.SOURCES]
    assert len(names) == len(set(names))
