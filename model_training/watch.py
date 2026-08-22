"""Live view of a training run, read from ``results.csv``.

Ultralytics appends one row per epoch, so this works against a run already in
progress and costs the training process nothing - it only reads a file the
trainer is writing anyway.

Run with::

    python -m model_training.watch                          # default run name
    python -m model_training.watch --run child_adult_smoke
    python -m model_training.watch --run child_adult_smoke --once
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from model_training import config

_COLUMNS = [
    ("epoch", "epoch"),
    ("train/box_loss", "train_box"),
    ("train/cls_loss", "train_cls"),
    ("val/box_loss", "val_box"),
    ("val/cls_loss", "val_cls"),
    ("metrics/mAP50(B)", "mAP50"),
    ("metrics/mAP50-95(B)", "mAP50-95"),
]


def _render(csv_path: Path, total_epochs: int, tail: int) -> str:
    import pandas as pd

    frame = pd.read_csv(csv_path)
    frame.columns = [c.strip() for c in frame.columns]
    available = [(src, label) for src, label in _COLUMNS if src in frame.columns]
    view = frame[[src for src, _ in available]].copy()
    view.columns = [label for _, label in available]

    done = len(view)
    lines = [f"run: {csv_path.parent.name}    epoch {done}/{total_epochs}", ""]
    lines.append(view.tail(tail).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if "mAP50-95" in view.columns and done:
        best_index = int(view["mAP50-95"].idxmax())
        best = view.loc[best_index]
        lines.append("")
        lines.append(f"best mAP50-95 {best['mAP50-95']:.4f} at epoch {int(best['epoch'])}")

        # The signature of memorisation: validation loss climbing while training
        # loss keeps falling. Only meaningful because the derived splits are
        # leak-free - on the original Roboflow splits this would say nothing.
        if "val_box" in view.columns and done >= 6:
            recent = view["val_box"].tail(3).mean()
            floor = view["val_box"].min()
            if recent > floor + 0.05:
                lines.append(
                    f"WATCH: val box loss {recent:.4f} vs best {floor:.4f} - "
                    f"may be starting to overfit"
                )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=config.HYPERPARAMETERS["name"])
    parser.add_argument("--interval", type=float, default=20.0, help="refresh seconds")
    parser.add_argument("--tail", type=int, default=12, help="epochs to show")
    parser.add_argument("--once", action="store_true", help="print once and exit")
    options = parser.parse_args()

    run_dir = config.RUNS_ROOT / options.run
    csv_path = run_dir / "results.csv"
    total_epochs = config.SMOKE_OVERRIDES["epochs"] if "smoke" in options.run else config.HYPERPARAMETERS["epochs"]

    while True:
        if not csv_path.exists():
            print(f"waiting for {csv_path} (epoch 1 still running) ...")
        else:
            output = _render(csv_path, total_epochs, options.tail)
            if not options.once:
                print("\033[2J\033[H", end="")  # clear screen
            print(output)
        if options.once:
            return
        try:
            time.sleep(options.interval)
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
