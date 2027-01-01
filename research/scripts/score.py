"""Score saved predictions. Usage: python -I score.py <research_dir>

Writes results/scores.json and prints markdown tables. Matching is IoU >= 0.5.
"""
import json
import sys
from collections import Counter
from pathlib import Path

research = Path(sys.argv[1])
sys.dont_write_bytecode = True
sys.path.append(str(Path(__file__).parent))
from score_lib import iou, items, reviewed, review, truth  # noqa: E402

NOT_EMPTY = set(json.loads((research / "annotations/not_empty.json").read_text())["ids"])
BUCKETS = [("<0.20", 0, .2), ("0.20-0.35", .2, .35), ("0.35-0.55", .35, .55), (">=0.55", .55, 2)]


def project(box, place):
    x, y, w, h = place
    return [x + box[0] * w, y + box[1] * h, x + box[2] * w, y + box[3] * h]


def score(rows, conf, subset, cond):
    c = Counter()
    for row in rows:
        image_id = row["id"]
        if row["cond"] != cond:
            continue
        preds = sorted((p for p in row["preds"] if p["conf"] >= conf), key=lambda p: -p["conf"])
        category = items[image_id]["category"]
        if subset == "empty":
            if category == "empty_room" and image_id not in NOT_EMPTY:
                c["rooms"] += 1
                c["room_child"] += any(p["cls"] == "child" for p in preds)
                c["room_adult"] += any(p["cls"] == "adult" for p in preds)
            continue
        if category == "empty_room" or (subset == "reviewed") != (image_id in reviewed):
            continue
        gt = truth(image_id)
        if gt is None:
            continue
        if row["place"]:
            gt = [(project(b, row["place"]), k) for b, k in gt]
            x, y, w, h = row["place"]
            preds = [p for p in preds
                     if x - .01 <= (p["box"][0] + p["box"][2]) / 2 <= x + w + .01
                     and y - .01 <= (p["box"][1] + p["box"][3]) / 2 <= y + h + .01]
        used = set()
        for p in preds:
            cands = [(iou(p["box"], b), n) for n, (b, k) in enumerate(gt) if n not in used and k != "x"]
            best, n = max(cands, default=(0, None))
            if best >= 0.5:
                used.add(n)
                kind = gt[n][1]
                right = p["cls"] == ("adult" if kind == "a" else "child")
                c[f"{kind}_{'right' if right else 'swap'}"] += 1
                c[f"tp_{p['cls']}" if right else f"fp_{p['cls']}"] += 1
            elif not any(k == "x" and iou(p["box"], b) >= 0.3 for b, k in gt):
                c[f"fp_{p['cls']}"] += 1
        for n, (b, k) in enumerate(gt):
            if k == "x":
                continue
            height = b[3] - b[1]
            bucket = next(name for name, lo, hi in BUCKETS if lo <= height < hi)
            group = "a" if k == "a" else "k"
            hit = n in used
            c[f"{k}_total"] += 1
            c[f"{group}_{bucket}_total"] += 1
            if hit:
                p_ok = c  # found
                p_ok[f"{group}_{bucket}_found"] += 1
        # Frame-level "child alone", the product's trigger.
        kinds = [k for _, k in gt]
        has_child, has_adult = any(k in "yoc" for k in kinds), "a" in kinds
        if not has_child or "x" in kinds:
            continue
        says_child = any(p["cls"] == "child" for p in preds)
        says_adult = any(p["cls"] == "adult" for p in preds)
        if has_adult:
            c["withadult_total"] += 1
            c["false_alert"] += says_child and not says_adult
        else:
            c["alone_total"] += 1
            c["missed_nochild"] += not says_child
            c["missed_phantom_adult"] += says_child and says_adult
    return c


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "-"


def class_scores(c, kinds, cls):
    right = sum(c[f"{k}_right"] for k in kinds)
    total = sum(c[f"{k}_total"] for k in kinds)
    return pct(right, total), pct(c[f"tp_{cls}"], c[f"tp_{cls}"] + c[f"fp_{cls}"]), total


preds = {p.stem.removeprefix("preds_"): json.loads(p.read_text())
         for p in sorted((research / "results").glob("preds_*.json"))}
everything = {}


def table(title, header, make_row):
    print(f"\n### {title}\n\n| model | " + " | ".join(header) + " |")
    print("|" + "---|" * (len(header) + 1))
    for name, rows in preds.items():
        print(f"| {name} | " + " | ".join(make_row(name, rows)) + " |")


def cached(name, rows, conf, subset, cond):
    key = f"{name}|{conf}|{subset}|{cond}"
    if key not in everything:
        everything[key] = score(rows, conf, subset, cond)
    return everything[key]


for conf in (0.35, 0.5):
    def main_row(name, rows, conf=conf, subset="reviewed", young="y"):
        c = cached(name, rows, conf, subset, "normal")
        cr, cp, _ = class_scores(c, young, "child")
        ar, ap, _ = class_scores(c, "a", "adult")
        return [cr, cp, ar, ap]

    table(f"Hand-reviewed set, conf {conf}: child is about 4 or under",
          ["child recall", "child precision", "adult recall", "adult precision", "older-child recall as child"],
          lambda n, r: main_row(n, r) + [class_scores(cached(n, r, conf, "reviewed", "normal"), "o", "child")[0]])
    table(f"Unreviewed set, conf {conf}: child is any Boy/Girl label",
          ["child recall", "child precision", "adult recall", "adult precision"],
          lambda n, r: main_row(n, r, subset="rest", young="c"))
    table(f"Child-alone trigger per frame, conf {conf} (both sets)",
          ["alone frames", "missed: child not seen", "missed: phantom adult", "with-adult frames", "false alert"],
          lambda n, r: (lambda c: [str(c["alone_total"]), pct(c["missed_nochild"], c["alone_total"]),
                                   pct(c["missed_phantom_adult"], c["alone_total"]), str(c["withadult_total"]),
                                   pct(c["false_alert"], c["withadult_total"])])(
              cached(n, r, conf, "reviewed", "normal") + cached(n, r, conf, "rest", "normal")))
    table(f"Empty rooms, conf {conf}", ["rooms", "false child", "false adult"],
          lambda n, r: (lambda c: [str(c["rooms"]), f"{100 * c['room_child'] / c['rooms']:.1f}%",
                                   f"{100 * c['room_adult'] / c['rooms']:.1f}%"])(cached(n, r, conf, "empty", "normal")))
    table(f"Simulated night, conf {conf} (reviewed set; rooms)",
          ["child recall", "adult recall", "room false child", "room false adult"],
          lambda n, r: (lambda c, e: [class_scores(c, "y", "child")[0], class_scores(c, "a", "adult")[0],
                                      pct(e["room_child"], e["rooms"]), pct(e["room_adult"], e["rooms"])])(
              cached(n, r, conf, "reviewed", "night"), cached(n, r, conf, "empty", "night")))

for group, label in (("k", "children (all ages)"), ("a", "adults")):
    def size_row(name, rows, group=group):
        c = Counter()
        for cond in ("normal", "s50", "s30", "s15"):
            c += cached(name, rows, 0.35, "reviewed", cond)
        return [f"{pct(c[f'{group}_{b}_found'], c[f'{group}_{b}_total'])} (n={c[f'{group}_{b}_total']})"
                for b, _, _ in BUCKETS]

    table(f"Box found (either class) by subject height, {label}, conf 0.35, real + shrunk frames",
          [b for b, _, _ in BUCKETS], size_row)

for conf in (0.35,):
    table("Correct-class recall by shrink factor, conf 0.35 (child<=4 / adult)",
          ["full", "50%", "30%", "15%"],
          lambda n, r: [f"{class_scores(c, 'y', 'child')[0]} / {class_scores(c, 'a', 'adult')[0]}"
                        for c in (cached(n, r, 0.35, "reviewed", x) for x in ("normal", "s50", "s30", "s15"))])

(research / "results/scores.json").write_text(json.dumps(everything, indent=1, sort_keys=True))
