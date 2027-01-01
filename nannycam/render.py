"""Draw detections on a frame, at a size that survives scaling."""

from __future__ import annotations

import cv2
import numpy as np

COLORS = {"child": (120, 200, 60), "adult": (40, 150, 250)}


def annotate(bgr: np.ndarray, detections) -> np.ndarray:
    image = bgr.copy()
    unit = max(1, round(image.shape[1] / 640))
    for det in detections:
        color = COLORS.get(det.class_name, (200, 200, 200))
        cv2.rectangle(image, (det.x1, det.y1), (det.x2, det.y2), color, 2 * unit)
        label = f"{det.class_name} {det.confidence:.0%}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * unit, unit)
        top = max(0, det.y1 - h - 8 * unit)
        cv2.rectangle(image, (det.x1, top), (det.x1 + w + 8 * unit, top + h + 8 * unit), color, -1)
        cv2.putText(image, label, (det.x1 + 4 * unit, top + h + 3 * unit),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * unit, (20, 20, 20), unit, cv2.LINE_AA)
    return image


def encode_jpeg(bgr: np.ndarray, max_width: int = 1280, quality: int = 82) -> bytes:
    height, width = bgr.shape[:2]
    if width > max_width:
        bgr = cv2.resize(bgr, (max_width, round(height * max_width / width)),
                         interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("could not encode the picture")
    return data.tobytes()
