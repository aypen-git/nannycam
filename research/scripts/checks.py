"""Sanity checks on two surprising results. Usage: python -I checks.py <research_dir> <repo_models_dir> <sheet_out>

1. Night ablation: which part of the simulated-night transform breaks detection?
2. Contact sheet of v7f11 adult "false positives" on the hand-reviewed set.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

sys.dont_write_bytecode = True
sys.path.append(str(Path(__file__).parent))
research, repo_models, sheet_out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
oi = research / "data/openimages"
index = json.loads((research / "annotations/sheet_index.json").read_text())[:240]


def gray(img):
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def dim(img, gain):
    g = gray(img).astype(np.float32) / 255
    return ((g ** 1.6) * gain * 255).astype(np.uint8)


VARIANTS = {"colour": lambda i: i, "grayscale": gray, "gray_dim0.8": lambda i: dim(i, .8),
            "gray_dim0.55": lambda i: dim(i, .55)}
frames = [cv2.imread(str(oi / "images" / f"{i}.jpg")) for i in index]
manifest = json.loads((repo_models / "MANIFEST.json").read_text())
table = {}
for m in manifest["models"]:
    key = m["name"].split("_")[0]
    model = YOLO(str(repo_models / m["file"]))
    table[key] = {}
    for name, fn in VARIANTS.items():
        found = sum(bool(len(model.predict(fn(f), imgsz=int(m["imgsz"]), conf=.35, device="mps", verbose=False)[0].boxes))
                    for f in frames)
        table[key][name] = round(100 * found / len(frames))
    print(key, "% of people-images with any detection:", table[key])
(research / "results/night_ablation.json").write_text(json.dumps(table, indent=1))

from score_lib import truth, iou  # noqa: E402

cells = []
for row in json.loads((research / "results/preds_v7f11.json").read_text()):
    if row["cond"] != "normal" or row["id"] not in index:
        continue
    gt = truth(row["id"])
    if gt is None:
        continue
    for p in row["preds"]:
        if p["cls"] == "adult" and p["conf"] >= .35 and not any(
                iou(p["box"], b) >= (0.5 if k == "a" else 0.3) for b, k in gt if k in "ax"):
            cells.append((row["id"], p["box"]))
print("v7f11 adult false positives:", len(cells))
sheet = Image.new("RGB", (1920, 1600), "black")
for n, (image_id, box) in enumerate(cells[:30]):
    im = Image.open(oi / "images" / f"{image_id}.jpg").convert("RGB")
    im.thumbnail((320, 320))
    ImageDraw.Draw(im).rectangle([box[0] * im.width, box[1] * im.height, box[2] * im.width, box[3] * im.height],
                                 outline="red", width=3)
    sheet.paste(im, ((n % 6) * 320, (n // 6) * 320))
sheet.save(sheet_out)
