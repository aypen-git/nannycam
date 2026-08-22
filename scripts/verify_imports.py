"""Verify all pipeline modules import cleanly and config loads."""

from nannycam import load_config
from nannycam.alerts import AlertDispatcher
from nannycam.audio import CryAccumulator, CryClassifier
from nannycam.capture import FrameGrabber
from nannycam.dashboard import MonitoringDashboard
from nannycam.detect import PersonBabyDetector
from nannycam.impact import ImpactGate
from nannycam.pose import PoseEstimator
from nannycam.presence import IsolationMonitor
from nannycam.scorer import EventScorer

MODULES = [
    FrameGrabber,
    PersonBabyDetector,
    PoseEstimator,
    IsolationMonitor,
    CryClassifier,
    CryAccumulator,
    ImpactGate,
    EventScorer,
    AlertDispatcher,
    MonitoringDashboard,
]


def main() -> None:
    names = [cls.__name__ for cls in MODULES]
    print("All modules imported successfully:")
    for name in names:
        print(f"  ✓ {name}")

    cfg = load_config()
    print("\nConfiguration loaded:")
    print(f"  ✓ isolation tier1={cfg.isolation_tier1_minutes}m, tier2={cfg.isolation_tier2_minutes}m")
    print(f"  ✓ cry gap={cfg.cry_gap_seconds}s, threshold={cfg.cry_accumulation_threshold_seconds}s")
    print(
        f"  ✓ impact radius={cfg.impact_proximity_radius_px}px, "
        f"velocity={cfg.impact_velocity_threshold}, recoil={cfg.impact_recoil_window_frames} frames"
    )


if __name__ == "__main__":
    main()
