"""Recover which source image or video a file came from, using only its name.

Deliberately free of any config or filesystem dependency, so every rule here is
testable in isolation - which matters, because these are the rules that have
broken most often. Twice in one week an annotation tool rewrote filenames on
export and grouping silently degraded to one group per file, producing a
dataset that scored beautifully and had train/test leakage throughout.

Filename inference is a *heuristic*, and this module is written on the
assumption that it will be defeated again. Two things protect against that:
``looks_like_frame`` lets the builder detect the degradation and refuse to
proceed, and any source can ship a ``groups.csv`` to bypass inference entirely.
"""

from __future__ import annotations

import re
from pathlib import Path

# Roboflow encodes filenames as `<id>_<ext>.rf.<hash>.<ext>`, e.g.
# `10011_jpg.rf.3IhLZZbGlBWwaOxHBBo1.jpg`. Both tails must come off to recover
# the source image id that its ~3 augmented variants share.
_ROBOFLOW_HASH = re.compile(r"\.rf\.[0-9a-zA-Z]+$")
_EXT_TAG = re.compile(r"_(jpg|jpeg|png|bmp|webp)$", re.IGNORECASE)

# Label Studio stores uploads as "<8 hex chars>-<original name>", and the hash
# is per *file*, not per batch - so left in place it makes every frame of one
# video look like a different video. The original name survives as a suffix.
_UPLOAD_HASH = re.compile(r"^[0-9a-f]{8}-")

# Frame exports name files "<video name>_<zero-padded index>". Three digits
# minimum, so an ordinary name ending in a small number ("clip_12") is not
# mistaken for an indexed frame.
_FRAME_INDEX = re.compile(r"_\d{3,}$")

# Deliberately unanchored, unlike _FRAME_INDEX. This answers "is this file a
# video frame at all", and must still say yes when a tool has appended
# something *after* the index (`clip_000150_abc123`). Anchoring it would make
# the degradation check blind to exactly the manglings it exists to catch.
_LOOKS_LIKE_FRAME = re.compile(r"_\d{3,}")


def base_image_id(filename: str) -> str:
    """Return the source image id shared by all augmented variants of a file."""
    stem = Path(filename).stem
    stem = _UPLOAD_HASH.sub("", stem)
    stem = _ROBOFLOW_HASH.sub("", stem)
    return _EXT_TAG.sub("", stem)


def video_group_id(filename: str) -> str:
    """Return the source video shared by every frame extracted from it.

    Frames pulled seconds apart show the same room, people and clothing. Keeping
    them in one split is what stops validation from scoring images that are
    effectively copies of training data.
    """
    return _FRAME_INDEX.sub("", base_image_id(filename))


def looks_like_frame(filename: str) -> bool:
    """Whether this file appears to be an extracted video frame at all.

    Used to scope the degradation check: a source of unrelated single images
    legitimately produces one group per file and must not trigger it.
    """
    return bool(_LOOKS_LIKE_FRAME.search(base_image_id(filename)))


def resolve(source: dict):
    """Return the grouping function for a source."""
    return video_group_id if source.get("group_by_video") else base_image_id


def describe(source: dict) -> str:
    """Human-readable description of how a source is grouped, for the build log."""
    return "video prefix" if source.get("group_by_video") else "source image id"


def expects_multi_file_groups(source: dict) -> bool:
    """Whether this source should produce groups containing more than one file.

    Only sources that claim per-video grouping are held to that standard; a
    source of independent images has nothing to degrade from.
    """
    return bool(source.get("group_by_video"))


# ---------------------------------------------------------------------------
# Content-based grouping
# ---------------------------------------------------------------------------
#
# Filenames are a *proxy* for the thing we actually care about: "are these two
# images near-copies of each other?" Perceptual hashing measures that directly,
# so it needs no naming convention, no folder layout and no configuration.
#
# Measured on 175 real frames across 18 clips: at distance thresholds of 6, 10
# and 14, content clustering produced ZERO groups spanning more than one clip,
# while catching the 36% of within-clip pairs that are genuine near-copies.
#
# It does NOT replace the filename rules above. Roboflow's augmented variants -
# the same photo rotated and brightness-shifted - hash a median distance of 31
# apart, exactly as far as two unrelated photos. Content hashing catches 0% of
# them. The two signals are complementary and the builder unions both.

import numpy as np

# Popcount for every byte value, so Hamming distance over packed bits is a
# table lookup and a sum rather than a Python loop over 64 bits.
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# Distance at or below which two images are treated as near-copies. Measured
# safe (no cross-clip merges) up to 14; 10 leaves headroom.
NEAR_DUPLICATE_DISTANCE = 10


def perceptual_hash(image_path, size: int = 8):
    """Return a difference-hash of an image, or None if it cannot be decoded.

    dHash compares each pixel with its right-hand neighbour on a tiny greyscale
    thumbnail, so it tracks gross structure and ignores compression noise,
    brightness shifts and small crops - which is exactly the invariance wanted
    for "is this the same scene a moment later".
    """
    import cv2

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    small = cv2.resize(image, (size + 1, size), interpolation=cv2.INTER_AREA)
    return np.packbits(small[:, 1:] > small[:, :-1])


def hamming_row(one, many):
    """Hamming distance from one packed hash to each row of `many`."""
    return _POPCOUNT[one ^ many].sum(axis=1)
