"""Ground-truth loading and IoU, shared by score.py and checks.py."""
import json
from pathlib import Path

research = Path(__file__).resolve().parent.parent
items = {i["id"]: i for i in json.loads((research / "data/openimages/selection.json").read_text())}
index = json.loads((research / "annotations/sheet_index.json").read_text())
review = json.loads((research / "annotations/age_review.json").read_text())
reviewed = {image_id: n for n, image_id in enumerate(index[:review["reviewed"]])}

def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def truth(image_id):
    """[(box, kind)] with kind y / o / c (child, age unknown) / a / x (ignore), or None if unusable."""
    item = items[image_id]
    cell = reviewed.get(image_id)
    if cell is not None and cell in review["drop"]:
        return None
    over = {}
    if cell is not None:
        over = {int(t[:-1]): t[-1] for t in review["overrides"].get(str(cell), "").split()}
    child = "y" if cell is not None else "c"
    boxes = []
    for n, b in enumerate(item["boxes"]):
        kind = {"boy": child, "girl": child, "man": "a", "woman": "a", "person": "x"}[b["label"]]
        kind = over.get(n, "x" if b["group"] else kind)
        boxes.append((b["box"], kind, b["label"]))
    # Open Images often boxes one person twice (e.g. "Person" and "Girl").
    specific = [x for x in boxes if x[2] != "person" or x[1] != "x"]
    keep = []
    for box, kind, label in sorted(boxes, key=lambda x: x[1] == "x"):
        dup = next((k for k in keep if iou(box, k[0]) > (0.5 if label == "person" else 0.7)), None)
        if dup is None:
            keep.append((box, kind))
        elif kind != "x" and dup[1] != "x" and (kind == "a") != (dup[1] == "a"):
            keep[keep.index(dup)] = (dup[0], "x")  # annotators disagree child/adult
    return keep


