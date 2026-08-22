"""Collect every trained checkpoint into models/ with its provenance recorded.

Checkpoints were accumulating in three places at once - ``models/`` under
hand-written names, ``model_training/runs/*/weights/`` under run names, and
whatever directory the last rented GPU's results were unzipped into. Nothing
recorded which file came from which run, what it was trained at, or how it
scored, so telling two 5.3 MB ``best.pt`` files apart meant loading both.

This copies each run's ``best.pt`` into ``models/`` under a canonical name and
writes ``MANIFEST.json`` alongside, carrying the provenance and metrics that
were previously only recoverable by digging through ``results.csv``.

The manifest is what ``nannycam.detect.registry`` reads, so the app no longer
depends on ``model_training/runs/`` existing at all - runs can be archived or
deleted without breaking deployment.

Run::

    python -m model_training.consolidate_models
    python -m model_training.consolidate_models --dry-run
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from model_training import config

MODELS_DIR = config.PROJECT_ROOT / "models"
MANIFEST = MODELS_DIR / "MANIFEST.json"
ARCHIVE = MODELS_DIR / "archive"

# run directory -> (canonical name, human label, note). Ordered oldest first.
# Only runs worth keeping as deployment candidates appear here; smoke runs and
# superseded experiments stay in model_training/runs/ as history.
KNOWN_RUNS = [
    ("child_adult_v6_n", "v6n_yolo11n_960",
     "v6 - yolo11n @960",
     "Full fine-tune. Best in-distribution, weakest on unfamiliar footage."),
    ("child_adult_v6", "v6s_yolo11s_960",
     "v6 - yolo11s @960",
     "3.6x the parameters of v6n for no measurable gain. 21 FPS."),
    ("child_adult_v7_n_freeze11", "v7f11_yolo11n_960",
     "v7 - yolo11n @960, backbone frozen",
     "COCO backbone fixed, neck+head adapted. Best balance of the two."),
    ("child_adult_v7_n_freeze23", "v7f23_yolo11n_960",
     "v7 - yolo11n @960, head only",
     "Maximum COCO retention. Best generalisation, weakest in-distribution."),
]

# Pre-dating the runs directory, so provenance is only what the file itself says.
LEGACY = [
    ("baby_detector.pt", "v5_yolo11n_640", "v5 - yolo11n @640",
     "Long-time production model. Detects nothing below 0.20 of frame height."),
    ("baby_detector_v2_backup.pt", "v2_yolo11n_640", "v2 - yolo11n @640", "Superseded."),
    ("baby_detector_v1.pt", "v1_yolo11n_640", "v1 - yolo11n @640", "Superseded."),
]


def find_run(run_name: str) -> Path | None:
    """Locate a run in either the project or the external archive.

    Runs come back from rented GPUs into whatever directory they were unzipped
    to, and grouping them (e.g. `runs/freeze0/<run>`) is a reasonable way to
    keep an archive tidy - so search rather than assume a fixed layout.
    """
    roots = [config.RUNS_ROOT, config.RUNS_ARCHIVE_EXTERNAL]
    for root in roots:
        if not root.is_dir():
            continue
        direct = root / run_name
        if (direct / "weights" / "best.pt").is_file():
            return direct
        # One level of grouping, e.g. runs/freeze0/child_adult_v6_n
        for child in sorted(root.iterdir()):
            nested = child / run_name
            if child.is_dir() and (nested / "weights" / "best.pt").is_file():
                return nested
    return None


def _digest(path: Path) -> str:
    return hashlib.blake2b(path.read_bytes(), digest_size=8).hexdigest()


def _run_facts(run_dir: Path) -> dict:
    """Pull training settings and best metrics out of a run, so the manifest
    does not depend on the run surviving."""
    facts: dict = {}
    args = run_dir / "args.yaml"
    if args.is_file():
        for line in args.read_text().splitlines():
            for key in ("model", "imgsz", "batch", "epochs", "freeze", "patience", "scale"):
                if line.startswith(f"{key}:"):
                    raw = line.split(":", 1)[1].strip()
                    facts[key] = None if raw in ("null", "") else raw
    results = run_dir / "results.csv"
    if results.is_file():
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(results))]
        if rows:
            best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
            facts.update(
                epochs_run=len(rows),
                best_epoch=int(float(best["epoch"])),
                best_mAP50=round(float(best["metrics/mAP50(B)"]), 4),
                best_mAP50_95=round(float(best["metrics/mAP50-95(B)"]), 4),
                train_hours=round(float(rows[-1]["time"]) / 3600, 2),
            )
    return facts


def consolidate(dry_run: bool = False) -> dict:
    MODELS_DIR.mkdir(exist_ok=True)
    entries: list[dict] = []
    seen_digests: dict[str, str] = {}

    for run_name, canonical, label, note in KNOWN_RUNS:
        run_dir = find_run(run_name)
        if run_dir is None:
            print(f"  missing, skipped: {run_name}")
            continue
        weights = run_dir / "weights" / "best.pt"
        target = MODELS_DIR / f"{canonical}.pt"
        digest = _digest(weights)
        entry = {
            "name": canonical, "label": label, "note": note,
            "file": target.name, "digest": digest,
            "source_run": run_name, "source_path": str(run_dir),
            **_run_facts(run_dir),
        }
        entries.append(entry)
        seen_digests.setdefault(digest, canonical)
        if not dry_run and (not target.exists() or _digest(target) != digest):
            shutil.copy2(weights, target)

    for filename, canonical, label, note in LEGACY:
        source = MODELS_DIR / filename
        if not source.is_file():
            continue
        digest = _digest(source)
        target = MODELS_DIR / f"{canonical}.pt"
        entries.append({
            "name": canonical, "label": label, "note": note,
            "file": target.name, "digest": digest, "source_run": None,
            "model": "yolo11n.pt", "imgsz": "640",
        })
        if not dry_run and not target.exists():
            shutil.copy2(source, target)

    manifest = {
        "classes": config.CLASS_NAMES,
        "note": (
            "Generated by model_training/consolidate_models.py. imgsz matters: a "
            "960-trained model run at 640 loses most of its small-object recall, "
            "so registry.py reads it from here rather than assuming a default."
        ),
        "models": entries,
    }
    if not dry_run:
        MANIFEST.write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest = consolidate(dry_run=args.dry_run)
    print(f"\n{'name':22} {'imgsz':>6} {'freeze':>7} {'mAP50-95':>9} {'hrs':>6}  file")
    print("-" * 82)
    for e in manifest["models"]:
        print(f"{e['name']:22} {str(e.get('imgsz','?')):>6} {str(e.get('freeze') or '-'):>7} "
              f"{str(e.get('best_mAP50_95','-')):>9} {str(e.get('train_hours','-')):>6}  {e['file']}")
    print("-" * 82)
    print(f"{len(manifest['models'])} checkpoints")
    if args.dry_run:
        print("\nDRY RUN - nothing copied.")
    else:
        print(f"\nWritten to {MODELS_DIR}")
        print(f"Manifest:  {MANIFEST}")


if __name__ == "__main__":
    main()
