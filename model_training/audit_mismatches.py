"""One-off diagnostic: separate genuine model errors from ground-truth label
noise on the child<->adult confusion found in evaluate.py's confusion matrix.

For every test-split image, each ground-truth box is matched to the model's
closest prediction by IoU. Where the matched prediction disagrees with the
ground-truth class, both boxes are drawn on the same image and saved, so a
human can judge each case directly: is this the model getting it wrong, or is
the ground-truth label itself questionable?

Not part of the regular pipeline - a throwaway tool for this specific question.

Run with::

    python -m model_training.audit_mismatches --run child_adult_v2_smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from model_training import config


def _iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _load_gt(label_path: Path, w: int, h: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls = int(float(parts[0]))
        cx, cy, bw, bh = (float(p) for p in parts[1:])
        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
        boxes.append((cls, (x1, y1, x2, y2)))
    return boxes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="child_adult_v2_smoke")
    parser.add_argument("--split", default="test")
    parser.add_argument("--iou", type=float, default=0.5, help="match threshold between GT and prediction")
    parser.add_argument("--conf", type=float, default=0.25, help="prediction confidence floor")
    options = parser.parse_args()

    from ultralytics import YOLO

    weights = config.RUNS_ROOT / options.run / "weights" / "best.pt"
    model = YOLO(str(weights))

    image_dir = config.DERIVED_ROOT / options.split / "images"
    label_dir = config.DERIVED_ROOT / options.split / "labels"
    out_dir = config.GATES_ROOT / f"mismatch_audit_{options.run}_{options.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in config.IMAGE_EXTENSIONS)

    found = {"child_to_adult": 0, "adult_to_child": 0}
    for img_path in images:
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        gt = _load_gt(label_dir / f"{img_path.stem}.txt", w, h)
        if not gt:
            continue

        result = model.predict(str(img_path), conf=options.conf, device=config.HYPERPARAMETERS["device"], verbose=False)[0]
        preds = []
        if result.boxes is not None:
            for box in result.boxes:
                cls = int(box.cls[0])
                confv = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                preds.append((cls, confv, (x1, y1, x2, y2)))

        canvas = image.copy()
        mismatch_here = False
        for gt_cls, gt_box in gt:
            best_iou, best_pred = 0.0, None
            for p_cls, p_conf, p_box in preds:
                iou = _iou_xyxy(gt_box, p_box)
                if iou > best_iou:
                    best_iou, best_pred = iou, (p_cls, p_conf, p_box)

            if best_pred is None or best_iou < options.iou or best_pred[0] == gt_cls:
                continue

            mismatch_here = True
            if gt_cls == config.CHILD_ID and best_pred[0] == config.ADULT_ID:
                found["child_to_adult"] += 1
            elif gt_cls == config.ADULT_ID and best_pred[0] == config.CHILD_ID:
                found["adult_to_child"] += 1

            gx1, gy1, gx2, gy2 = map(int, gt_box)
            cv2.rectangle(canvas, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)
            cv2.putText(canvas, f"GT:{config.CLASS_NAMES[gt_cls]}", (gx1, max(16, gy1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            px1, py1, px2, py2 = map(int, best_pred[2])
            cv2.rectangle(canvas, (px1, py1), (px2, py2), (0, 0, 255), 2)
            cv2.putText(canvas, f"pred:{config.CLASS_NAMES[best_pred[0]]} {best_pred[1]:.2f}", (px1, py2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        if mismatch_here:
            cv2.imwrite(str(out_dir / img_path.name), canvas)

    print(f"child(GT) -> adult(pred) mismatches: {found['child_to_adult']}  <- the one we care about")
    print(f"adult(GT) -> child(pred) mismatches: {found['adult_to_child']}")
    print(f"rendered to: {out_dir}")


if __name__ == "__main__":
    main()
