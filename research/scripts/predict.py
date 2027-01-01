"""Run every checkpoint over every test condition and save raw boxes.

Usage: python -I predict.py <research_dir> <repo_models_dir>
Writes <research_dir>/results/preds_<model>.json. Conditions:
  normal   the downloaded image
  night    simulated infrared: grayscale, darkened, noisy (NOT real IR)
  s50/s30/s15  image shrunk to 50/30/15 % and pasted onto an empty-room photo
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

research, repo_models = Path(sys.argv[1]), Path(sys.argv[2])
oi = research / "data/openimages"
out = research / "results"
out.mkdir(exist_ok=True)
stock = research / "models_stock"
stock.mkdir(exist_ok=True)

items = json.loads((oi / "selection.json").read_text())
index = json.loads((research / "annotations/sheet_index.json").read_text())
reviewed = set(index[:json.loads((research / "annotations/age_review.json").read_text())["reviewed"]])
rooms = sorted(i["id"] for i in items if i["category"] == "empty_room")

manifest = json.loads((repo_models / "MANIFEST.json").read_text())
MODELS = {m["name"].split("_")[0]: (repo_models / m["file"], int(m["imgsz"])) for m in manifest["models"]}
# Stock COCO: yolov8n at 640 is what the app falls back to; yolo11n/s are comparisons.
MODELS |= {"coco8n": (stock / "yolov8n.pt", 640), "coco11n": (stock / "yolo11n.pt", 640),
           "coco11n960": (stock / "yolo11n.pt", 960), "coco11s960": (stock / "yolo11s.pt", 960)}


def load(image_id):
    return cv2.imread(str(oi / "images" / f"{image_id}.jpg"))


def night(img, seed):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    g = (g ** 1.6) * 0.55 * 255
    g += np.random.default_rng(seed).normal(0, 9, g.shape)
    return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def shrink(img, image_id, scale):
    """Return the composite and [x, y, w, h] of the pasted photo in canvas fractions."""
    rng = random.Random(f"{image_id}-{scale}")
    canvas = cv2.resize(load(rng.choice(rooms)), (1280, 720))
    f = min(1280 * scale / img.shape[1], 720 * scale / img.shape[0])
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    x, y = rng.randrange(0, 1280 - w + 1), rng.randrange(0, 720 - h + 1)
    canvas[y:y + h, x:x + w] = small
    return canvas, [x / 1280, y / 720, w / 1280, h / 720]


def jobs():
    for item in items:
        yield item["id"], "normal", load(item["id"]), None
        if item["id"] in reviewed or item["category"] == "empty_room":
            yield item["id"], "night", night(load(item["id"]), int(item["id"], 16) % 2**32), None
        if item["id"] in reviewed and item["category"] != "empty_room":
            for scale in (50, 30, 15):
                img, place = shrink(load(item["id"]), item["id"], scale / 100)
                yield item["id"], f"s{scale}", img, place


for key, (weights, imgsz) in MODELS.items():
    dest = out / f"preds_{key}.json"
    if dest.exists():
        continue
    model = YOLO(str(weights))
    rows = []
    for image_id, cond, img, place in jobs():
        r = model.predict(img, imgsz=imgsz, conf=0.25, device="mps", verbose=False)[0]
        boxes = []
        for xyxyn, c, conf in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            name = r.names[int(c)]
            name = {"baby": "child"}.get(name, name)
            if name in ("child", "adult", "person"):
                if name == "person":  # the app's fallback rule: short box = child
                    name_app = "child" if xyxyn[3] - xyxyn[1] < 0.35 else "adult"
                else:
                    name_app = name
                boxes.append({"box": xyxyn, "cls": name_app, "conf": round(conf, 4)})
        rows.append({"id": image_id, "cond": cond, "place": place, "preds": boxes})
    dest.write_text(json.dumps(rows))
    print(key, len(rows), "frames")
