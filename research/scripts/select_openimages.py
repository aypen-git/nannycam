"""Pick held-out Open Images V7 (test + validation) images and write their ground truth.

Usage: python -I select_openimages.py <meta_dir> <out_dir>
Writes <out_dir>/selection.json. Deterministic (seed 1337).
"""
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

meta, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

BOX = {"/m/01bl7v": "boy", "/m/05r655": "girl", "/m/04yx4": "man",
       "/m/03bt1vf": "woman", "/m/01g317": "person"}
BABY_TAGS = {"/m/0jnvp", "/m/01bgsw"}  # Baby, Toddler (image-level)
ROOM_TAGS = {"/m/02_58j", "/m/061hd_", "/m/03f6tq", "/m/02pv0pf"}  # bedroom, cot, living room, nursery
PERSON_TAGS = set(BOX) | BABY_TAGS | {"/m/0ytgt", "/m/02p0tk3", "/m/0dzct"}

QUOTA = {"baby": 700, "child_adult": 450, "adult_only": 200, "empty_room": 400}

images = []
for split, box_csv, label_csv in (
    ("test", "test-annotations-bbox.csv", "oidv7-test-annotations-human-imagelabels.csv"),
    ("validation", "validation-annotations-bbox.csv", "oidv7-val-annotations-human-imagelabels.csv"),
):
    boxes = defaultdict(list)
    depiction = set()
    with open(meta / box_csv, newline="") as f:
        for r in csv.DictReader(f):
            if r["LabelName"] not in BOX:
                continue
            if r["IsDepiction"] == "1":
                depiction.add(r["ImageID"])
            boxes[r["ImageID"]].append({
                "label": BOX[r["LabelName"]],
                "box": [float(r["XMin"]), float(r["YMin"]), float(r["XMax"]), float(r["YMax"])],
                "group": r["IsGroupOf"] == "1",
            })
    pos = defaultdict(set)
    with open(meta / label_csv, newline="") as f:
        for r in csv.DictReader(f):
            if float(r["Confidence"]) == 1:
                pos[r["ImageID"]].add(r["LabelName"])
    for image_id in sorted(set(boxes) | set(pos)):
        if image_id in depiction:
            continue
        b, tags = boxes.get(image_id, []), pos.get(image_id, set())
        kinds = {x["label"] for x in b}
        children, adults = kinds & {"boy", "girl"}, kinds & {"man", "woman"}
        if tags & BABY_TAGS and b:
            cat = "baby"
        elif children and adults:
            cat = "child_adult"
        elif adults and not children and "person" not in kinds and tags & ROOM_TAGS:
            cat = "adult_only"
        elif tags & ROOM_TAGS and not b and not tags & PERSON_TAGS:
            cat = "empty_room"
        else:
            continue
        images.append({"id": image_id, "split": split, "category": cat, "boxes": b})

rng = random.Random(1337)
rng.shuffle(images)
picked = []
for cat, n in QUOTA.items():
    pool = [i for i in images if i["category"] == cat]
    print(f"{cat}: {len(pool)} available, taking {min(n, len(pool))}")
    picked += pool[:n]
(out / "selection.json").write_text(json.dumps(picked))
