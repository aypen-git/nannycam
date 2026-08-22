#!/usr/bin/env python3
"""Run isolation detection on a video file or RTSP stream.

Usage examples
--------------
# Test against the bundled fixture (short thresholds so events show up in 25 s):
  python scripts/run_isolation.py \\
      nannycam/test-fixtures/m2-res_640p.mp4 \\
      --tier1-seconds 5 --tier2-seconds 12

# Live RTSP feed with production thresholds:
  python scripts/run_isolation.py rtsp://192.168.1.10:554/stream
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path when run directly
sys.path.insert(0, str(Path(__file__).parent.parent))

from nannycam.detect import PersonBabyDetector
from nannycam.pipeline import run_isolation_pipeline
from nannycam.presence.isolation_monitor import IsolationEventKind


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Isolation detection pipeline")
    p.add_argument("source", help="Video file path or RTSP URL")
    p.add_argument(
        "--tier1-seconds", type=float, default=300.0,
        help="Seconds baby alone before Tier 1 alert (default: 300 = 5 min)",
    )
    p.add_argument(
        "--tier2-seconds", type=float, default=900.0,
        help="Seconds baby alone before Tier 2 alert (default: 900 = 15 min)",
    )
    p.add_argument(
        "--fps", type=int, default=15,
        help="Target FPS for frame timestamps (default: 15)",
    )
    p.add_argument(
        "--skip", type=int, default=1,
        help="Process every Nth frame (default: 1 = all frames). Use 2-4 to speed up.",
    )
    p.add_argument(
        "--model", default=None,
        help="Path to fine-tuned YOLO weights. Omit to use pretrained fallback.",
    )
    p.add_argument(
        "--device", default="cpu", choices=["cpu", "mps", "cuda"],
        help="Inference device (default: cpu)",
    )
    return p.parse_args()


def _fmt_ts(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def main() -> None:
    args = _parse_args()

    detector = PersonBabyDetector(args.model, device=args.device)

    print(f"Source : {args.source}")
    print(f"Device : {args.device}")
    print(f"Tier 1 : {args.tier1_seconds:.0f}s  Tier 2 : {args.tier2_seconds:.0f}s")
    print(f"Skip   : every {args.skip} frame(s)")
    print("-" * 60)

    frame_count = [0]
    t0 = time.time()

    def on_frame(frame, detections, new_events):
        frame_count[0] += 1
        if frame_count[0] % 30 == 0:
            elapsed = time.time() - t0
            fps = frame_count[0] / elapsed if elapsed > 0 else 0
            labels = ", ".join(f"{d.class_name}({d.confidence:.2f})" for d in detections) or "—"
            print(f"[{_fmt_ts(frame.timestamp)}] frame {frame.index:4d} | {fps:.1f} fps | {labels}")

        for ev in new_events:
            tier_label = "⚠️  TIER 1" if ev.kind == IsolationEventKind.TIER1 else "🚨 TIER 2"
            print(
                f"\n{tier_label} ISOLATION EVENT"
                f"\n  Time     : {_fmt_ts(ev.timestamp)}"
                f"\n  Duration : {ev.duration_seconds:.1f}s baby alone\n"
            )

    # Wrap detector to honour --skip
    class SkippingDetector:
        def __init__(self, inner, skip: int):
            self._inner = inner
            self._skip = skip
            self._last: list = []

        def detect(self, frame):
            if frame.index % self._skip == 0:
                self._last = self._inner.detect(frame)
            return self._last

    wrapped = SkippingDetector(detector, args.skip)

    events = run_isolation_pipeline(
        source=args.source,
        detector=wrapped,
        tier1_seconds=args.tier1_seconds,
        tier2_seconds=args.tier2_seconds,
        fps=args.fps,
        on_frame=on_frame,
    )

    elapsed = time.time() - t0
    print("-" * 60)
    print(f"Processed {frame_count[0]} frames in {elapsed:.1f}s")
    print(f"Isolation events: {len(events)}")
    for ev in events:
        print(f"  [{_fmt_ts(ev.timestamp)}] {ev.kind.value}  ({ev.duration_seconds:.1f}s alone)")

    if not events:
        print("  (no isolation events — try --tier1-seconds / --tier2-seconds if testing short clips)")


if __name__ == "__main__":
    main()
