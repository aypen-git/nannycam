"""Experiment, no retraining: when two boxes of any class overlap (IoU > 0.6), keep the surer one.

Usage: python -I postprocess.py <research_dir>   (adds results/preds_<model>+nms.json)
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.append(str(Path(__file__).parent))
from score_lib import iou  # noqa: E402

results = Path(sys.argv[1]) / "results"
for model in ("v1", "v7f11"):
    rows = json.loads((results / f"preds_{model}.json").read_text())
    for row in rows:
        keep = []
        for p in sorted(row["preds"], key=lambda p: -p["conf"]):
            if all(iou(p["box"], k["box"]) <= 0.6 for k in keep):
                keep.append(p)
        row["preds"] = keep
    (results / f"preds_{model}+nms.json").write_text(json.dumps(rows))
