"""Stage E - per-class metrics and an over/underfitting diagnosis.

Three things this reports that ``model.train()``'s own summary does not make
obvious:

1. **Per-class** precision/recall/AP. Aggregate mAP hides the case that matters
   here - `child` learned well from real labels while `adult` learned little from
   pseudo-labels, averaging out to a respectable-looking number.
2. **An explicit over/underfitting verdict** from the loss curves, which is only
   meaningful because the derived splits are leak-free. On the original Roboflow
   splits validation was ~90% training data and this diagnosis would be a lie.
3. **A caveat on the adult numbers** whenever Gate 1 found too few adults, so a
   flattering adult AP is not mistaken for a working detector.

Run with::

    python -m model_training.evaluate --run child_adult_smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from model_training import config


def _load_history(run_dir: Path):
    import pandas as pd

    csv = run_dir / "results.csv"
    if not csv.exists():
        return None
    frame = pd.read_csv(csv)
    frame.columns = [c.strip() for c in frame.columns]
    return frame


def _column(frame, *candidates):
    for name in candidates:
        if name in frame.columns:
            return frame[name]
    return None


def diagnose_fit(frame) -> tuple[str, dict]:
    """Classify the run as overfitting, underfitting, or healthy."""
    fitness = _column(frame, "metrics/mAP50-95(B)", "metrics/mAP50-95")
    val_box = _column(frame, "val/box_loss")
    train_box = _column(frame, "train/box_loss")
    if fitness is None or val_box is None or train_box is None:
        return "UNKNOWN - results.csv missing expected columns", {}

    epochs = len(frame)
    best_epoch = int(fitness.idxmax()) + 1
    best_fitness = float(fitness.max())
    final_fitness = float(fitness.iloc[-1])

    # Compare the last fifth of training against the epoch validation loss
    # bottomed out. Rising validation loss with still-falling training loss is
    # the signature of memorisation.
    tail = max(1, epochs // 5)
    val_min_epoch = int(val_box.idxmin()) + 1
    val_rise = float(val_box.iloc[-tail:].mean() - val_box.min())
    train_fall = float(train_box.iloc[0] - train_box.iloc[-tail:].mean())

    facts = {
        "epochs_completed": epochs,
        "best_epoch": best_epoch,
        "best_mAP50_95": round(best_fitness, 4),
        "final_mAP50_95": round(final_fitness, 4),
        "val_box_loss_min_epoch": val_min_epoch,
        "val_box_loss_rise_since_min": round(val_rise, 4),
        "train_box_loss_total_fall": round(train_fall, 4),
    }

    if val_rise > 0.05 and train_fall > 0.05 and val_min_epoch < epochs * 0.8:
        verdict = (
            f"OVERFITTING - validation box loss bottomed at epoch {val_min_epoch} and has "
            f"risen {val_rise:.3f} since, while training loss kept falling. "
            f"Best weights are from epoch {best_epoch}; use best.pt, not last.pt."
        )
    elif best_epoch >= epochs * 0.9:
        # Peak accuracy landed in the final tenth of the schedule, so the run was
        # cut off rather than converged. Requiring best_epoch to be the very last
        # epoch missed this: a peak at 28 of 30 is still 'not finished'.
        verdict = (
            f"NOT CONVERGED (underfitting) - best mAP50-95 came at epoch {best_epoch} of "
            f"{epochs}, i.e. still improving when training stopped. Raise epochs, and "
            f"only then judge the model."
        )
    else:
        verdict = (
            f"HEALTHY - best mAP50-95 {best_fitness:.3f} at epoch {best_epoch} of {epochs}, "
            f"no sustained validation-loss divergence."
        )
    return verdict, facts


def _per_class(metrics) -> list[dict]:
    rows = []
    for i, class_id in enumerate(metrics.ap_class_index):
        precision, recall, ap50, ap = metrics.box.class_result(i)
        rows.append(
            {
                "class": config.CLASS_NAMES[int(class_id)],
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "mAP50": round(float(ap50), 4),
                "mAP50-95": round(float(ap), 4),
            }
        )
    return rows


def _report_ood(weights) -> None:
    """Report agreement with a general detector on footage never trained on.

    Informational, never a gate. The score is built on stock COCO's opinion
    rather than ground truth, so it can be wrong in both directions - it cannot
    tell child from adult, and a model that finds people COCO misses is
    penalised for it. What it does reliably is catch the failure the test split
    structurally cannot see: a model that has specialised so hard on the
    training distribution that it stops recognising people in unfamiliar
    settings. That is worth a human reading it, not an automated veto.
    """
    clips = [c for c in config.OOD_BENCHMARK_CLIPS if Path(c).is_file()]
    if not clips:
        return
    try:
        from ultralytics import YOLO

        from model_training.ood_benchmark import sample_frames, score
    except Exception:
        return

    print("\n--- generalisation on unseen footage (informational) ---")
    reference = YOLO("yolo11n.pt")
    model = YOLO(str(weights))
    found = total = 0
    for clip in clips:
        frames = sample_frames(Path(clip), every=60)
        refs = [
            [b.xyxy[0].tolist()
             for b in reference.predict(f, classes=[0], conf=0.25, verbose=False)[0].boxes]
            for f in frames
        ]
        if not any(refs):
            continue
        result = score(model, frames, refs, conf=0.25, iou_thresh=0.5)
        found += result["found"]
        total += result["total"]
        print(f"  {Path(clip).name[:44]:46} {result['recall'] * 100:>5.1f}%  "
              f"(missed median height {result['missed_median_height']:.3f})")
    if not total:
        return
    agreement = found / total
    print(f"  {'AGREEMENT WITH STOCK COCO':46} {agreement * 100:>5.1f}%  ({found}/{total})")
    if agreement < config.OOD_WEAK_THRESHOLD:
        print(
            f"\n  ** WEAK GENERALISATION ** - below {config.OOD_WEAK_THRESHOLD:.0%}. This model misses\n"
            "  people a general detector finds on footage unlike its training data.\n"
            "  Not a failure of this run, and not measurable from the split above -\n"
            "  but treat the mAP numbers as in-distribution only.\n"
            "  If the misses are large subjects it is a domain gap (try --freeze 11);\n"
            "  if they are small it is a scale gap (more distant-subject data)."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=config.HYPERPARAMETERS["name"])
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument(
        "--no-ood", action="store_true",
        help="skip the generalisation check on unseen clips (it adds ~30s)",
    )
    options = parser.parse_args()

    run_dir = config.RUNS_ROOT / options.run
    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        raise SystemExit(f"No weights at {weights}. Train first.")

    from ultralytics import YOLO

    print(f"Evaluating {weights} on split '{options.split}'\n")
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(config.DERIVED_YAML),
        split=options.split,
        device=config.HYPERPARAMETERS["device"],
        # Without an explicit project/name, Ultralytics writes to ./runs/detect/val
        # at the current working directory - outside model_training/ and outside
        # the gitignore. Keep evaluation artefacts beside the run they describe.
        project=str(config.RUNS_ROOT),
        name=f"{options.run}_eval_{options.split}",
        exist_ok=True,
        plots=True,
        verbose=False,
    )

    rows = _per_class(metrics)
    print(f"{'class':8} {'precision':>10} {'recall':>8} {'mAP50':>8} {'mAP50-95':>10}")
    print("-" * 48)
    for row in rows:
        print(
            f"{row['class']:8} {row['precision']:>10.4f} {row['recall']:>8.4f} "
            f"{row['mAP50']:>8.4f} {row['mAP50-95']:>10.4f}"
        )
    print("-" * 48)
    print(f"{'ALL':8} {'':>10} {'':>8} {metrics.box.map50:>8.4f} {metrics.box.map:>10.4f}")

    gate1_path = config.GATES_ROOT / "gate1_class_balance.json"
    if gate1_path.exists():
        gate1 = json.loads(gate1_path.read_text())
        if not gate1.get("pass", True):
            print(
                f"\n  CAVEAT: Gate 1 found an adult:child ratio of "
                f"{gate1['adult_child_ratio']:.3f}, below the {gate1['threshold']} floor.\n"
                f"  The adult row above is not evidence of a working adult detector."
            )

    if not options.no_ood:
        _report_ood(weights)

    frame = _load_history(run_dir)
    if frame is not None:
        verdict, facts = diagnose_fit(frame)
        print("\n--- fit diagnosis (valid on leak-free splits) ---")
        for key, value in facts.items():
            print(f"  {key:28} {value}")
        print(f"\n  VERDICT: {verdict}")

    # Report where THIS evaluation wrote, not the training-time plots for the
    # validation split - those describe a different split and a different run.
    print(f"\n  confusion matrix ({options.split}): {metrics.save_dir}/confusion_matrix_normalized.png")
    print(f"  PR curve         ({options.split}): {metrics.save_dir}/BoxPR_curve.png")
    print(f"  training curves           : {run_dir}/results.png")


if __name__ == "__main__":
    main()
