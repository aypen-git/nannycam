"""Tests for upload label parsing, validation and class normalisation.

These guard the path that decides what enters the training set. The failures
they prevent are silent ones - inverted classes or pixel coordinates produce a
wrong model, not an error.
"""

from __future__ import annotations

from model_training import config, label_io


def test_valid_label_parses() -> None:
    boxes, errors = label_io.parse_label("0 0.5 0.5 0.2 0.4\n1 0.3 0.3 0.1 0.2\n")
    assert errors == []
    assert boxes == [(0, 0.5, 0.5, 0.2, 0.4), (1, 0.3, 0.3, 0.1, 0.2)]


def test_blank_lines_and_missing_trailing_newline_are_tolerated() -> None:
    """Several source datasets ship labels with no trailing newline."""
    boxes, errors = label_io.parse_label("\n0 0.5 0.5 0.2 0.4\n\n1 0.3 0.3 0.1 0.2")
    assert errors == []
    assert len(boxes) == 2


def test_wrong_field_count_is_reported() -> None:
    boxes, errors = label_io.parse_label("0 0.5 0.5")
    assert boxes == []
    assert any("expected 5 values" in e for e in errors)


def test_out_of_range_class_is_rejected() -> None:
    boxes, errors = label_io.parse_label("2 0.5 0.5 0.2 0.2")
    assert boxes == []
    assert any("not 0 or 1" in e for e in errors)


def test_pixel_coordinates_are_rejected() -> None:
    """A 640x480 pixel box must not be silently accepted as normalised."""
    boxes, errors = label_io.parse_label("0 320 240 100 80")
    assert boxes == []
    assert any("normalised" in e for e in errors)


def test_zero_size_box_is_rejected() -> None:
    boxes, errors = label_io.parse_label("0 0.5 0.5 0.0 0.4")
    assert boxes == []
    assert any("positive" in e for e in errors)


def test_empty_label_is_flagged() -> None:
    """Empty labels poisoned an earlier dataset; they must never pass silently."""
    boxes, errors = label_io.parse_label("\n  \n")
    assert boxes == []
    assert errors


def test_one_bad_line_does_not_discard_good_ones() -> None:
    boxes, errors = label_io.parse_label("0 0.5 0.5 0.2 0.4\ngarbage\n1 0.3 0.3 0.1 0.2")
    assert len(boxes) == 2
    assert len(errors) == 1


def test_adult_zero_convention_is_inverted() -> None:
    source = [(0, 0.5, 0.5, 0.2, 0.4), (1, 0.3, 0.3, 0.1, 0.2)]
    result = label_io.to_our_convention(source, source_is_adult_zero=True)
    assert result[0][0] == config.ADULT_ID
    assert result[1][0] == config.CHILD_ID


def test_matching_convention_is_left_alone() -> None:
    source = [(0, 0.5, 0.5, 0.2, 0.4), (1, 0.3, 0.3, 0.1, 0.2)]
    result = label_io.to_our_convention(source, source_is_adult_zero=False)
    assert result == source


def test_conversion_preserves_geometry() -> None:
    source = [(0, 0.123456, 0.654321, 0.2, 0.4)]
    result = label_io.to_our_convention(source, source_is_adult_zero=True)
    assert result[0][1:] == source[0][1:]


def test_format_round_trips_through_parse() -> None:
    boxes = [(config.CHILD_ID, 0.5, 0.5, 0.2, 0.4), (config.ADULT_ID, 0.3, 0.3, 0.1, 0.2)]
    reparsed, errors = label_io.parse_label(label_io.format_label(boxes))
    assert errors == []
    assert reparsed == boxes


def test_safe_stem_strips_problem_characters() -> None:
    """A narrow no-break space in screenshot filenames previously broke shell globbing."""
    assert label_io.safe_stem("Screenshot 2026-08-03 at 3.09.20 PM.png") == "Screenshot_2026-08-03_at_3.09.20_PM"
    assert label_io.safe_stem("....png") == "upload"
