"""Per-frame latency on this Mac for a 1280x720 frame (pre + inference + NMS).

Usage: python -I speed.py <research_dir> <repo_models_dir>
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

research, repo_models = Path(sys.argv[1]), Path(sys.argv[2])
items = json.loads((research / "data/openimages/selection.json").read_text())[:100]
frames = [cv2.resize(cv2.imread(str(research / "data/openimages/images" / f"{i['id']}.jpg")), (1280, 720))
          for i in items]
models = {m["name"].split("_")[0]: (repo_models / m["file"], int(m["imgsz"]))
          for m in json.loads((repo_models / "MANIFEST.json").read_text())["models"]}
models["coco8n"] = (research / "models_stock/yolov8n.pt", 640)

result = {}
for key, (weights, imgsz) in models.items():
    result[key] = {}
    for device in ("mps", "cpu"):
        model = YOLO(str(weights))
        for f in frames[:5]:
            model.predict(f, imgsz=imgsz, device=device, verbose=False)
        times = []
        for f in frames:
            start = time.perf_counter()
            model.predict(f, imgsz=imgsz, device=device, conf=0.5, verbose=False)
            times.append((time.perf_counter() - start) * 1000)
        result[key][device] = {"median_ms": round(float(np.median(times)), 1),
                               "p95_ms": round(float(np.percentile(times, 95)), 1)}
    print(key, imgsz, result[key])
(research / "results/speed.json").write_text(json.dumps(result, indent=1))
