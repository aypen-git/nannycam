"""YOLO-based person and baby detection."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from nannycam.types import Detection, Frame

logger = logging.getLogger(__name__)

# Fraction of frame height below which a "person" box is heuristically
# treated as the child, when running in pretrained fallback mode (no
# fine-tuned baby/adult classifier available). Rough by design — revisit
# once Stage 2.1's fine-tuned classifier is available.
_FALLBACK_CHILD_HEIGHT_FRAC = 0.35

# Class names are read out of the checkpoint itself, so a model trained before
# the class was renamed still emits "baby". Without this map every downstream
# `class_name == "child"` check silently stops matching and the isolation
# feature reports an empty room forever - no error, no warning, just an alert
# that never fires. Normalising here means one boundary owns the translation
# and every checkpoint we have ever produced keeps working.
_LEGACY_CLASS_NAMES = {"baby": "child"}


class PersonBabyDetector:
    """Run YOLOv8 inference to detect people, adults, and babies in a frame.

    Two modes, same output interface either way (``Detection.class_name`` is
    always ``"child"`` or ``"adult"``):

    * **Fine-tuned mode** — ``model_path`` points to a Stage 2.1 checkpoint
      trained on ``child``/``adult`` classes directly. Used as-is.
    * **Fallback mode** — ``model_path`` is ``None`` or missing. Loads
      pretrained COCO YOLOv8n (``person`` class only) and applies a
      heuristic: any "person" box shorter than
      ``_FALLBACK_CHILD_HEIGHT_FRAC`` of the frame height is labeled
      ``"child"``, the rest ``"adult"``. This lets every downstream module
      (``IsolationMonitor``, ``ImpactGate``) run today with zero weights
      file, without ever needing to know which mode is active.

    Example::

        detector = PersonBabyDetector(None)  # fallback mode, no file needed
        detections = detector.detect(frame)

    Args:
        model_path: Path to a fine-tuned Ultralytics ``.pt`` weights file,
            or ``None``/missing to use pretrained fallback mode.
        confidence_threshold: Minimum class confidence to keep a box.
        device: Inference device passed to Ultralytics (``"cpu"``, ``"mps"``, ``"cuda"``).
        imgsz: Inference resolution, or ``None`` (default) to use whatever the
            checkpoint was trained at.

            ``None`` is the right default and an explicit number is the dangerous
            one. Ultralytics stores the training ``imgsz`` inside the .pt file and
            inherits it when none is passed, so a 960-trained model already runs
            at 960 by itself. Passing a *smaller* number silently overrides that:
            measured on v6-n, forcing 640 drops recall in the 0.00-0.10 frame
            -height band from 15.4% to **zero**, with no error and no warning.
            Only set this when you deliberately want a resolution other than the
            trained one - to trade accuracy for speed, say - and measure the cost.
    """

    def __init__(
        self,
        model_path: str | Path | None,
        confidence_threshold: float = 0.5,
        device: str = "cpu",
        imgsz: int | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.imgsz = imgsz
        self._model = None
        self._fallback_mode = False

    def load(self) -> None:
        """Load YOLO weights.  Deferred until first use so imports stay lightweight."""
        # Ultralytics reports anonymous usage to its servers and can install
        # packages by itself. Neither belongs in something watching a nursery.
        # These are read when it is first imported.
        if self.model_path is not None and self.model_path.exists():
            os.environ.setdefault("YOLO_OFFLINE", "true")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO

        if self.model_path is not None and self.model_path.exists():
            self._model = YOLO(str(self.model_path))
            self._fallback_mode = False
        else:
            if self.model_path is not None:
                logger.warning(
                    "Fine-tuned weights not found at %s — falling back to "
                    "pretrained YOLOv8n with a size heuristic for baby/adult. "
                    "This is NOT the real classifier; run Stage 2.1 training "
                    "when ready.",
                    self.model_path,
                )
            else:
                logger.warning(
                    "No model_path given — using pretrained YOLOv8n with a "
                    "size heuristic for baby/adult. This is NOT the real "
                    "classifier; run Stage 2.1 training when ready."
                )
            self._model = YOLO("yolov8n.pt")  # auto-downloads pretrained COCO weights
            self._fallback_mode = True

        self._model.to(self.device)

    def detect(self, frame: Frame) -> list[Detection]:
        """Detect people/babies/adults in a single frame.

        Args:
            frame: Input frame from :class:`~nannycam.capture.FrameGrabber`.

        Returns:
            List of :class:`~nannycam.types.Detection` sorted by descending confidence.
        """
        if self._model is None:
            self.load()

        assert self._model is not None
        # Omit imgsz entirely when unset, rather than passing a default: an
        # explicit value overrides the checkpoint's own trained resolution.
        predict_kwargs = {"verbose": False}
        if self.imgsz is not None:
            predict_kwargs["imgsz"] = self.imgsz
        results = self._model(frame.bgr, **predict_kwargs)[0]
        detections: list[Detection] = []
        frame_height = frame.bgr.shape[0]

        if results.boxes is None:
            return detections

        names: dict[int, str] = results.names
        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < self.confidence_threshold:
                continue
            cls_id = int(box.cls[0])
            raw_class = names.get(cls_id, str(cls_id))
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())

            if self._fallback_mode:
                if raw_class != "person":
                    continue  # ignore non-person COCO classes entirely
                box_height_frac = (y2 - y1) / frame_height
                class_name = (
                    "child" if box_height_frac < _FALLBACK_CHILD_HEIGHT_FRAC else "adult"
                )
            else:
                class_name = _LEGACY_CLASS_NAMES.get(raw_class, raw_class)

            detections.append(
                Detection(
                    class_name=class_name,
                    confidence=conf,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def detect_numpy(self, bgr: np.ndarray, timestamp: float = 0.0, index: int = 0) -> list[Detection]:
        """Convenience wrapper that accepts a raw BGR array."""
        return self.detect(Frame(index=index, timestamp=timestamp, bgr=bgr))
