#!/usr/bin/env python3
"""Measure cry detection on a folder of labelled clips. Prints numbers, saves nothing.

Expects the ESC layout: a CSV with ``filename`` and ``category`` beside the .wav files,
where ``crying_baby`` is the positive class.

    python scripts/eval_cry.py path/to/esc10
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nannycam.audio.cry_classifier import CryClassifier  # noqa: E402
from nannycam.audio.listener import ffmpeg_windows  # noqa: E402


def main() -> None:
    root = Path(sys.argv[1])
    table = next(root.glob("*.csv"))
    labels = {r["filename"]: r["category"] for r in csv.DictReader(table.open())}
    model = CryClassifier().load()
    clips: dict[str, list[list[float]]] = defaultdict(list)
    for name, category in labels.items():
        path = root / name
        if path.is_file():
            clips[category].append([
                model.classify(w, 0.0).confidence
                for w in ffmpeg_windows(str(path), realtime=False)
                if len(w) >= model.window_samples // 2 and w.any()
            ])
    print("Share of clips with at least 1 / 2 windows at or above each score")
    thresholds = (0.1, 0.2, 0.3, 0.5)
    print(f"{'category':18}{'clips':>6}" + "".join(f"{t:>14}" for t in thresholds))
    for category, scored in sorted(clips.items(), key=lambda kv: kv[0] != "crying_baby"):
        cells = []
        for t in thresholds:
            hits = [sum(s >= t for s in clip) for clip in scored]
            one, two = (sum(h >= n for h in hits) / len(hits) for n in (1, 2))
            cells.append(f"{one:>7.0%}/{two:<6.0%}")
        print(f"{category:18}{len(scored):>6}" + "".join(cells))


if __name__ == "__main__":
    main()
