#!/usr/bin/env python3
"""Evaluate the isolation FEATURE, not the detector underneath it.

Every metric this project has produced so far describes per-frame detection.
None of them answer the question the product actually rests on: how often would
this fire a wrong alert, and would it miss a real one?

Those are not the same question, and the difference is temporal. The isolation
timer resets the instant an adult is detected, so a spurious 5-minute alert
needs ~900 *consecutive* sampled frames of wrongly believing no adult is there.
A model that misses the adult 40% of the time but never twice in a row will
never false-alarm. Average recall is close to irrelevant; the run-length
distribution of the errors is everything.

So this measures runs, then extrapolates - which is what makes a verdict
possible from six minutes of footage rather than six hours.

Ground truth is interval-based, not per-frame: a CSV of "adult is present from
t=a to t=b" per clip. Most clips need one line. Without it, provisional truth is
bootstrapped from stock COCO (2+ people in frame implies an adult is present)
and every number is marked PROVISIONAL.

Run::

    python scripts/eval_isolation.py --models v7f11 v7f23
    python scripts/eval_isolation.py --truth truth.csv --fps 3
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from nannycam.detect import PersonBabyDetector, registry  # noqa: E402
from nannycam.types import Frame  # noqa: E402

# Thresholds we report against, in seconds. tier1/tier2 defaults are 5 and 15
# minutes; the shorter ones show where the cliff is.
THRESHOLDS_S = (30, 60, 180, 300, 900)


_VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".m4v")


def _clip_key(value: str) -> str:
    """Clip stem from a CSV cell, with or without a file extension.

    Not ``Path(value).stem``. Our clips are named like
    ``rapidsave.com_daycare_cctv_...`` and ``Path.stem`` treats everything after
    the last dot as a suffix, so a bare stem collapses to ``rapidsave`` while the
    same name with ``.mp4`` resolves correctly. Three different clips then share
    one key, no clip matches its own intervals, and every one of them silently
    falls back to provisional COCO truth - the labelling work discarded with no
    error anywhere.
    """
    name = value.strip()
    lowered = name.lower()
    for suffix in _VIDEO_SUFFIXES:
        if lowered.endswith(suffix):
            return name[: -len(suffix)]
    return name


def load_truth(path: Path | None) -> dict[str, list[tuple[float, float]]]:
    """clip stem -> list of (start_s, end_s) intervals where an adult is present."""
    truth: dict[str, list[tuple[float, float]]] = defaultdict(list)
    if path and path.is_file():
        with open(path, newline="") as handle:
            for row in csv.reader(handle):
                if len(row) >= 3 and not row[0].lstrip().startswith("#"):
                    truth[_clip_key(row[0])].append((float(row[1]), float(row[2])))
    return truth


def coco_adult_present(frames: list[np.ndarray]) -> list[bool]:
    """Provisional truth: two or more people in frame implies an adult is present.

    Crude, and stated as such wherever it is used. COCO cannot tell an adult
    from a child, so this leans on the fact that our footage is overwhelmingly
    adult-plus-child scenes. It exists so the measurement can run today; a real
    interval CSV replaces it and is always preferred.
    """
    from ultralytics import YOLO

    coco = YOLO("yolo11n.pt")
    return [
        len(coco.predict(f, classes=[0], conf=0.25, verbose=False)[0].boxes) >= 2
        for f in frames
    ]


def runs_of_true(flags: list[bool]) -> list[int]:
    """Lengths of every consecutive run of True."""
    out, current = [], 0
    for flag in flags:
        if flag:
            current += 1
        elif current:
            out.append(current)
            current = 0
    if current:
        out.append(current)
    return out


def rule_of_three_upper(observed: int, exposure_hours: float) -> float:
    """95% upper bound on rate when nothing was observed.

    With zero events in a short window you cannot claim "this never happens" -
    only that the rate is below roughly 3/exposure. Reporting that instead of a
    bare zero is the difference between an honest bound and false confidence.
    """
    if observed or exposure_hours <= 0:
        return observed / exposure_hours if exposure_hours else float("nan")
    return 3.0 / exposure_hours


def evaluate(model_key: str, clips: list[Path], truth: dict, fps: int, conf: float) -> dict:
    choice = registry.by_key(model_key)
    if choice is None or not choice.exists:
        raise SystemExit(f"unknown or missing model: {model_key}")
    detector = PersonBabyDetector(str(choice.path), confidence_threshold=conf, device="cpu")

    false_alone_runs: list[int] = []       # we say alone, truth says an adult is there
    phantom_adult_runs: list[int] = []     # truth says alone, we see an adult (suppresses alerts)
    adult_seen = adult_actual = 0
    total_frames = 0
    provisional = False
    # Pooled totals hid a single-clip artifact once already: 162 of 162 phantom
    # frames came from one instructional close-up whose framing (adult at 0.90 of
    # frame height) no nanny cam ever produces, and where the COCO fallback could
    # not see the swaddled newborn as a second person. Every number here is now
    # reported per clip as well, so one unrepresentative clip cannot masquerade
    # as a property of the model.
    per_clip: list[dict] = []

    for clip in clips:
        cap = cv2.VideoCapture(str(clip))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, round(src_fps / fps))
        frames, stamps = [], []
        for index in range(0, n, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
                stamps.append(index / src_fps)
        cap.release()
        if not frames:
            continue

        intervals = truth.get(clip.stem)
        if intervals:
            truth_adult = [any(a <= t <= b for a, b in intervals) for t in stamps]
        else:
            provisional = True
            truth_adult = coco_adult_present(frames)

        pred_child, pred_adult = [], []
        for i, frame in enumerate(frames):
            dets = detector.detect(Frame(index=i, timestamp=stamps[i], bgr=frame))
            names = {d.class_name for d in dets}
            pred_child.append("child" in names)
            pred_adult.append("adult" in names)

        # An alert needs BOTH: we think a child is there and we think no adult is.
        clip_false = runs_of_true(
            [c and not p and t for c, p, t in zip(pred_child, pred_adult, truth_adult)]
        )
        clip_phantom = runs_of_true(
            [p and not t for p, t in zip(pred_adult, truth_adult)]
        )
        clip_actual = sum(truth_adult)
        clip_seen = sum(1 for p, t in zip(pred_adult, truth_adult) if t and p)

        total_frames += len(frames)
        adult_actual += clip_actual
        adult_seen += clip_seen
        false_alone_runs += clip_false
        phantom_adult_runs += clip_phantom

        per_clip.append({
            "clip": clip.stem,
            "frames": len(frames),
            "labelled": bool(intervals),
            "adult_recall": clip_seen / clip_actual if clip_actual else float("nan"),
            "false_alone_runs": sorted(clip_false, reverse=True),
            "phantom_adult_runs": sorted(clip_phantom, reverse=True),
        })

    return {
        "model": model_key,
        "frames": total_frames,
        "hours": total_frames / fps / 3600,
        "adult_recall": adult_seen / adult_actual if adult_actual else float("nan"),
        "false_alone_runs": sorted(false_alone_runs, reverse=True),
        "phantom_adult_runs": sorted(phantom_adult_runs, reverse=True),
        "per_clip": per_clip,
        "provisional": provisional,
        "fps": fps,
    }


def _label(seconds: int) -> str:
    return f"{seconds // 60}min" if seconds >= 60 else f"{seconds}s"


def report(result: dict) -> None:
    fps = result["fps"]
    runs = result["false_alone_runs"]
    phantom = result["phantom_adult_runs"]
    hours = result["hours"]

    print(f"\n{'=' * 62}")
    print(f"MODEL: {result['model']}    FPS: {fps}    footage: {hours * 60:.1f} min")
    if result["provisional"]:
        print("*** PROVISIONAL - ground truth bootstrapped from COCO, not labelled ***")
    print("=" * 62)

    print(f"\nAdult miss rate:            {(1 - result['adult_recall']) * 100:5.1f}%"
          "     (frames where an adult was present and we did not see one)")

    print("\nFALSE-ALONE RUNS  (we would start an isolation timer that should not run)")
    if not runs:
        print("  none observed")
    else:
        arr = np.array(runs)
        print(f"  count    {len(arr):>8}")
        for label, value in (("median", np.median(arr)),
                             ("p95", np.percentile(arr, 95)), ("max", arr.max())):
            print(f"  {label:8} {value:>8.0f} frames {value / fps:6.1f}s")

    print("\nESTIMATED FALSE ALERTS PER CAMERA-DAY")
    for seconds in THRESHOLDS_S:
        need = seconds * fps
        observed = sum(1 for r in runs if r >= need)
        rate_h = rule_of_three_upper(observed, hours)
        marker = "" if observed else "  (none seen; 95% upper bound)"
        print(f"  {_label(seconds):>6} threshold: "
              f"{observed:>3} observed -> {rate_h * 24:9.1f} /camera-day{marker}")

    print("\nPHANTOM-ADULT RUNS  (we see an adult who is not there - SUPPRESSES real alerts)")
    if not phantom:
        print("  none observed")
    else:
        arr = np.array(phantom)
        print(f"  count {len(arr):>6}   median {np.median(arr) / fps:5.1f}s   "
              f"p95 {np.percentile(arr, 95) / fps:5.1f}s   max {arr.max() / fps:5.1f}s")
        print("  A phantom adult resets the timer. Any run longer than the gap between")
        print("  real detections can hold a genuine alert off indefinitely.")

    # The question the feature actually rests on, stated as a verdict rather than
    # left for the reader to derive from the run lengths.
    longest = max(phantom, default=0)
    for seconds in (300, 60):
        need = seconds * fps
        verdict = "YES" if longest >= need else "NO"
        print(f"  Would a {_label(seconds)} alert be suppressed by phantom adults?  {verdict}"
              f"   (longest phantom {longest} frames vs {need} needed)")

    # Per-clip, because pooled numbers hid a one-clip artifact once already.
    print("\nPER CLIP  (a metric driven by a single clip is a property of that clip)")
    print(f"  {'clip':44} {'frames':>6} {'recall':>7} {'false-alone':>12} {'phantom':>9}")
    for c in result.get("per_clip", []):
        fa, ph = c["false_alone_runs"], c["phantom_adult_runs"]
        recall = "-" if c["adult_recall"] != c["adult_recall"] else f"{c['adult_recall'] * 100:5.1f}%"
        flag = "" if c["labelled"] else "  ~"
        print(f"  {c['clip'][:44]:44} {c['frames']:>6} {recall:>7} "
              f"{f'{len(fa)}x max {max(fa, default=0)}':>12} "
              f"{f'{len(ph)}x max {max(ph, default=0)}':>9}{flag}")
    if any(not c["labelled"] for c in result.get("per_clip", [])):
        print("  ~ = COCO-bootstrapped truth, not labelled")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=["v7f11", "v7f23"])
    parser.add_argument("--clips", nargs="+", type=Path, default=None)
    parser.add_argument("--truth", type=Path, default=Path("truth_adult_intervals.csv"))
    parser.add_argument("--fps", type=int, default=3, help="sampling rate (deployment uses ~3)")
    parser.add_argument("--conf", type=float, default=0.5)
    args = parser.parse_args()

    clips = args.clips
    if not clips:
        from model_training import config
        # ISOLATION_EVAL_CLIPS, not OOD_BENCHMARK_CLIPS and not a glob of the
        # video directory. The glob is what pulled in an instructional close-up
        # and turned it into a headline claim about the product; config carries
        # the exclusion list and the reason for each entry.
        clips = sorted({Path(c) for c in config.ISOLATION_EVAL_CLIPS})
    clips = [c for c in clips if c.is_file()]
    if not clips:
        raise SystemExit("no clips found")

    truth = load_truth(args.truth)

    # A truth row naming a clip that is not in the set is labelling work being
    # thrown away. Silently falling back to COCO is how a typo becomes a
    # confident wrong number, so say so loudly.
    stems = {c.stem for c in clips}
    orphans = sorted(set(truth) - stems)
    if orphans:
        print(f"\n!! {len(orphans)} truth entries match no clip and will be IGNORED:")
        for name in orphans:
            print(f"     {name}")
        print("   (check for a typo, or a clip missing from ISOLATION_EVAL_CLIPS)\n")

    matched = len(stems & set(truth))
    print(f"{len(clips)} clips, ground truth for {matched} of them"
          f"{' (rest bootstrapped from COCO)' if matched < len(clips) else ''}")

    for key in args.models:
        report(evaluate(key, clips, truth, args.fps, args.conf))

    print("\n" + "=" * 62)
    print("Read the run lengths, not the miss rate. A high miss rate that never")
    print("persists cannot fire an alert; a low one that persists for minutes can.")


if __name__ == "__main__":
    main()
