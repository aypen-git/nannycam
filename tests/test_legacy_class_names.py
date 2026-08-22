"""A checkpoint trained before the class rename must still drive the pipeline.

Class names live inside the .pt file. models/baby_detector.pt emits "baby", and
after the rename every downstream `class_name == "child"` check would silently
stop matching - the isolation feature would report an empty room forever, with
no error anywhere. This is regression cover for that.
"""

from __future__ import annotations

import numpy as np
import pytest

from nannycam.baby_alone import derive_presence
from nannycam.detect.detector import _LEGACY_CLASS_NAMES, PersonBabyDetector
from nannycam.types import Detection, Frame


class _FakeBox:
    """Ultralytics hands back tensor-like rows, so .tolist() must exist."""

    def __init__(self, cls_id: int) -> None:
        self.conf = np.array([0.9])
        self.cls = np.array([cls_id])
        self.xyxy = np.array([[10.0, 10.0, 60.0, 90.0]])


class _FakeResult:
    """Mimics an Ultralytics result from a checkpoint using the OLD names."""

    names = {0: "baby", 1: "adult"}

    def __init__(self) -> None:
        self.boxes = [_FakeBox(0), _FakeBox(1)]


def test_legacy_baby_label_is_normalised_to_child() -> None:
    detector = PersonBabyDetector.__new__(PersonBabyDetector)
    # **_k so the stub keeps working as real call kwargs (imgsz, verbose) are added.
    detector._model = lambda *_a, **_k: [_FakeResult()]
    detector._fallback_mode = False
    detector.confidence_threshold = 0.25
    detector.imgsz = None

    frame = Frame(index=0, timestamp=0.0, bgr=np.zeros((200, 200, 3), dtype="uint8"))
    names = {d.class_name for d in detector.detect(frame)}
    assert names == {"child", "adult"}, f"legacy label not normalised: {names}"


def test_normalised_label_drives_presence() -> None:
    """The rename must not break the feature it feeds."""
    child_present, adult_present = derive_presence([Detection("child", 0.9, 0, 0, 10, 10)])
    assert child_present and not adult_present


def test_map_is_not_applied_to_current_labels() -> None:
    assert _LEGACY_CLASS_NAMES.get("child", "child") == "child"
    assert _LEGACY_CLASS_NAMES.get("adult", "adult") == "adult"


def test_imgsz_is_omitted_when_unset() -> None:
    """Unset must mean "let the checkpoint decide", not "silently use 640".

    Ultralytics stores the training imgsz in the .pt file and inherits it when
    none is passed. Passing an explicit smaller value overrides that: forcing 640
    on the 960-trained v6-n drops recall in the 0.00-0.10 band from 15.4% to zero.
    So the absence of the kwarg is the correct behaviour, and is what this asserts.
    """
    seen = {}

    def fake_model(*_args, **kwargs):
        seen.update(kwargs)
        return [_FakeResult()]

    detector = PersonBabyDetector.__new__(PersonBabyDetector)
    detector._model = fake_model
    detector._fallback_mode = False
    detector.confidence_threshold = 0.25
    detector.imgsz = None

    frame = Frame(index=0, timestamp=0.0, bgr=np.zeros((200, 200, 3), dtype="uint8"))
    detector.detect(frame)
    assert "imgsz" not in seen, f"imgsz was forced despite being unset: {seen}"


def test_explicit_imgsz_is_passed_through() -> None:
    """An explicit value must still reach the model, for deliberate overrides."""
    seen = {}

    def fake_model(*_args, **kwargs):
        seen.update(kwargs)
        return [_FakeResult()]

    detector = PersonBabyDetector.__new__(PersonBabyDetector)
    detector._model = fake_model
    detector._fallback_mode = False
    detector.confidence_threshold = 0.25
    detector.imgsz = 960

    frame = Frame(index=0, timestamp=0.0, bgr=np.zeros((200, 200, 3), dtype="uint8"))
    detector.detect(frame)
    assert seen.get("imgsz") == 960, f"imgsz never reached the model: {seen}"
