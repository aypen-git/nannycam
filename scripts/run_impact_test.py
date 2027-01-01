#!/usr/bin/env python3
"""EXPERIMENT. Hit and shake detection does not work well enough to rely on.

It has never been validated: there is no lawful footage to measure it on. The monitor
does not run it, cannot be configured to run it, and sends no alert from it.

Run the impact gate against every clip in test-fixtures/ (Dev Plan Step 1.9).

Labels each clip "violence_sim" or "normal_care" by filename, runs the full
detect -> track -> pose -> impact-gate chain, and reports whether the gate
fired, its peak confidence, and the frame index of that peak — the real
accuracy check for whether proximity + velocity + recoil geometry alone can
separate a slap from a fast affectionate pat.

Usage
-----
  python scripts/run_impact_test.py
  python scripts/run_impact_test.py --skip 2 --max-frames 300
  python scripts/run_impact_test.py --proximity-radius-px 60 --velocity-threshold 150
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

# Ensure project root is on sys.path when run directly
sys.path.insert(0, str(Path(__file__).parent.parent))

from nannycam.detect import PersonBabyDetector
from nannycam.impact import ImpactGate
from nannycam.pipeline import FrameTrace, apply_reasoning, run_perception
from nannycam.pose import PoseEstimator
from nannycam.presence import IsolationMonitor
from nannycam.scorer import EventScorer
from nannycam.tracker import Tracker

_FIXTURES_DIR = Path(__file__).parent.parent / "nannycam" / "test-fixtures"


@dataclass
class ClipImpactResult:
    """Summary of one clip's impact-gate run — one row of the CLI/inspector table."""

    filename: str
    label: str
    fired: bool
    peak_confidence: float
    peak_frame_index: int | None


def label_from_filename(name: str) -> str:
    """Classify a fixture clip by filename convention: 'violence_sim' or 'normal_care'."""
    lowered = name.lower()
    if "violence_sim" in lowered:
        return "violence_sim"
    if "normal_care" in lowered:
        return "normal_care"
    return "unknown"


def run_clip(
    path: Path,
    *,
    proximity_radius_px: float,
    velocity_threshold: float,
    recoil_window_frames: int,
    tier1_minutes: float = 5.0,
    tier2_minutes: float = 15.0,
    device: str = "cpu",
    fps: float | None = None,
    max_frames: int | None = None,
    skip: int = 1,
) -> tuple[ClipImpactResult, list[FrameTrace]]:
    """Run the full perception + reasoning pipeline on one clip.

    Returns the aggregated :class:`ClipImpactResult` plus the full per-frame
    trace, so callers (this CLI, or ``inspector.py``) can reuse a single run
    for a detail view instead of processing the clip twice.
    """
    detector = PersonBabyDetector(None, device=device)
    pose_estimator = PoseEstimator(device=device)
    tracker = Tracker()

    perception = run_perception(
        source=str(path),
        detector=detector,
        pose_estimator=pose_estimator,
        tracker=tracker,
        fps=fps,
        max_frames=max_frames,
        skip=skip,
    )

    gate = ImpactGate(
        proximity_radius_px=proximity_radius_px,
        velocity_threshold=velocity_threshold,
        recoil_window_frames=recoil_window_frames,
    )
    traces = apply_reasoning(
        perception,
        isolation_monitor=IsolationMonitor(tier1_minutes=tier1_minutes, tier2_minutes=tier2_minutes),
        impact_gate=gate,
        scorer=EventScorer(),
    )

    fired_traces = [t for t in traces if t.diagnostics.result.triggered]
    peak = max(traces, key=lambda t: t.diagnostics.result.confidence, default=None)

    summary = ClipImpactResult(
        filename=path.name,
        label=label_from_filename(path.name),
        fired=bool(fired_traces),
        peak_confidence=peak.diagnostics.result.confidence if peak else 0.0,
        peak_frame_index=(peak.frame_index if peak and peak.diagnostics.result.confidence > 0 else None),
    )
    return summary, traces


def _print_table(results: list[ClipImpactResult]) -> None:
    cols = ("filename", "label", "fired", "peak_conf", "peak_frame")
    widths = (48, 13, 6, 10, 10)
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    print("  ".join("-" * w for w in widths))
    for r in results:
        row = (
            r.filename,
            r.label,
            "YES" if r.fired else "no",
            f"{r.peak_confidence:.2f}",
            str(r.peak_frame_index) if r.peak_frame_index is not None else "-",
        )
        print("  ".join(str(v).ljust(w) for v, w in zip(row, widths)))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the impact gate against every test-fixtures/ clip")
    p.add_argument("--fixtures-dir", default=str(_FIXTURES_DIR))
    p.add_argument("--proximity-radius-px", type=float, default=80.0)
    p.add_argument("--velocity-threshold", type=float, default=120.0)
    p.add_argument("--recoil-window-frames", type=int, default=10)
    p.add_argument("--fps", type=float, default=None, help="Default: the file's own rate")
    p.add_argument("--skip", type=int, default=2, help="Run detection/pose every Nth frame (default: 2)")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    print(__doc__.splitlines()[0], file=sys.stderr)
    fixtures_dir = Path(args.fixtures_dir)
    clips = sorted(fixtures_dir.glob("*.mp4"))
    if not clips:
        print(f"No .mp4 clips found in {fixtures_dir}", file=sys.stderr)
        raise SystemExit(1)

    results: list[ClipImpactResult] = []
    for clip in clips:
        print(f"Processing {clip.name} ...", file=sys.stderr)
        summary, _ = run_clip(
            clip,
            proximity_radius_px=args.proximity_radius_px,
            velocity_threshold=args.velocity_threshold,
            recoil_window_frames=args.recoil_window_frames,
            fps=args.fps,
            max_frames=args.max_frames,
            skip=args.skip,
            device=args.device,
        )
        results.append(summary)

    print()
    _print_table(results)


if __name__ == "__main__":
    main()
