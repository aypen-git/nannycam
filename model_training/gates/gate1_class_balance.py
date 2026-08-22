"""Gate 1 - is there enough `adult` signal to learn from at all?

This dataset was curated for child detection, so it is entirely possible that
few adults appear in frame. If pseudo-labelling yields very few adult boxes, the
2-class model cannot learn the class, and any adult AP the evaluation reports is
noise that should be disregarded rather than chased.

Diagnostic, not blocking: it reports the ratio and a verdict, and training
proceeds regardless. The verdict tells you how much to trust the adult metrics.

Run with::

    python -m model_training.gates.gate1_class_balance
"""

from __future__ import annotations

import json
from collections import Counter

from model_training import config


def collect() -> dict:
    per_split = {}
    for split in config.SPLITS:
        label_dir = config.DERIVED_ROOT / split / "labels"
        counts: Counter[int] = Counter()
        images_with = Counter()
        n_images = 0
        for label in sorted(label_dir.glob("*.txt")):
            n_images += 1
            present = set()
            for line in label.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    cls = int(float(parts[0]))
                    counts[cls] += 1
                    present.add(cls)
            for cls in present:
                images_with[cls] += 1
        per_split[split] = {
            "images": n_images,
            "child_boxes": counts[config.CHILD_ID],
            "adult_boxes": counts[config.ADULT_ID],
            "images_with_child": images_with[config.CHILD_ID],
            "images_with_adult": images_with[config.ADULT_ID],
        }
    return per_split


def main() -> None:
    per_split = collect()
    total_child = sum(s["child_boxes"] for s in per_split.values())
    total_adult = sum(s["adult_boxes"] for s in per_split.values())
    ratio = (total_adult / total_child) if total_child else 0.0

    print("GATE 1 - class balance after pseudo-labelling\n")
    header = f"{'split':7} {'images':>7} {'child':>7} {'adult':>7} {'imgs w/adult':>13}"
    print(header)
    print("-" * len(header))
    for split in config.SPLITS:
        s = per_split[split]
        print(
            f"{split:7} {s['images']:>7} {s['child_boxes']:>7} {s['adult_boxes']:>7} "
            f"{s['images_with_adult']:>13}"
        )
    print("-" * len(header))
    print(f"{'TOTAL':7} {'':>7} {total_child:>7} {total_adult:>7}")
    print(f"\nadult:child box ratio = {ratio:.3f}  (floor {config.GATE1_MIN_ADULT_RATIO})")

    if ratio >= config.GATE1_MIN_ADULT_RATIO:
        verdict = "PASS - enough adult signal for the adult metrics to carry meaning."
    else:
        verdict = (
            "FAIL - adults are too rare to learn. Training will still run, but treat the\n"
            "         reported adult AP as meaningless and rely on tomorrow's real dataset."
        )
    print(f"\nVERDICT: {verdict}")

    config.GATES_ROOT.mkdir(parents=True, exist_ok=True)
    config.assert_writable(config.GATES_ROOT / "gate1_class_balance.json").write_text(
        json.dumps(
            {
                "per_split": per_split,
                "total_child": total_child,
                "total_adult": total_adult,
                "adult_child_ratio": ratio,
                "threshold": config.GATE1_MIN_ADULT_RATIO,
                "pass": ratio >= config.GATE1_MIN_ADULT_RATIO,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
