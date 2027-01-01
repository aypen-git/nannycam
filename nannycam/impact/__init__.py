"""Hit and shake heuristics. EXPERIMENTAL and not connected to monitoring.

Unvalidated geometry on pose keypoints, kept for research. Nothing in
``nannycam.monitor`` imports this package, and a test holds it to that.
"""

from nannycam.impact.impact_gate import (
    ImpactDiagnostics,
    ImpactGate,
    ImpactGateResult,
    merge_adult_baby_pose,
)

__all__ = ["ImpactGate", "ImpactGateResult", "ImpactDiagnostics", "merge_adult_baby_pose"]
