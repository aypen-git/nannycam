"""Can this frame be reasoned about at all? The UNKNOWN gate.

"I do not see an adult" and "there is no adult" are different claims, and the
system is only safe if it can tell them apart. This module decides which one it
is entitled to make.

The motivating case is ``m2-res_640p``: a woman seated behind a window grille,
plainly visible to a person, whom the detector finds in 4% of frames while
locating 1.35 of roughly six children. Downstream that reads as *child present,
no adult* - the exact input that manufactures a false isolation alert.

Two tiers, because they become available at different points in a camera's life.

**Extreme guards** work on frame one and need no history: a lens cap, true
darkness, a blown-out window. They are set far from anything in our footage
rather than tuned to it, because measurement showed they cannot do the
discriminating work. Contrast on the degraded clip reads 0.116-0.197 against
0.174-0.177 on a clip where detection works acceptably - the distributions
overlap, so no contrast threshold separates them. The degraded clip is also the
*least* clipped of the set, and a healthy clip has lower Laplacian variance.
Pixel statistics detect catastrophe, not difficulty.

**Detector observation quality** is the better signal, and deliberately named
for what it measures. Low confidence means "the detector's observations look
abnormal", not "the camera is degraded": an unusual posture, a seated adult, or
a small distant person all depress confidence in a scene a person reads without
trouble. Since UNKNOWN is a consequential state, that distinction is kept in the
naming rather than being quietly collapsed.

It must be read over a window, not per frame. Per-frame confidence overlaps
completely across clips - the degraded clip's p95 (0.841) exceeds a healthy
clip's p95 (0.823), and a healthy clip's minimum (0.351) is below the degraded
clip's (0.429). Only the aggregate separates: median 0.611 against 0.723-0.829.
The low tail is the *worst* discriminator, which is the opposite of the intuition
that a collapse would show there first.

**Relative** signals compare against what this camera normally sees, and need
warm-up. They catch a camera that *changes*; they cannot catch one that was
badly placed from the day it was installed, because its baseline is the bad
state. That limitation is real and is why the windowed signal above exists.

Two traps this module is built to avoid:

*An empty room is not a degraded room.* One child and no adult is a legitimate
scene - it is the exact state the product exists to detect. A bare low-count
rule would raise UNKNOWN precisely when an alert matters most, suppressing the
alerts that matter. Count is therefore only ever judged against what *this*
camera normally sees, never against zero.

*A baseline must not learn the broken state.* A gradually dirtying lens or a
setting sun gets absorbed by a rolling average, which then reports the
degradation as normal. The baseline here updates only from frames it currently
judges healthy, so a scene that has gone bad stops teaching.

**On the confidence threshold specifically.** We have exactly one known-degraded
clip, and per-frame distributions overlap, so any threshold picked here would be
fitted to n=1. The default is therefore set *below* even the degraded clip's
windowed median: on current footage this signal never fires. The mechanism, the
measurement and the logging ship; the threshold is an output of the pilot, not
an input to it. Raising it before there is a distribution to raise it against
would be guessing with a state that suppresses real alerts.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from statistics import median

import cv2
import numpy as np

# Image statistics are computed on a downscaled copy. Contrast, clipping and
# luminance are scale-invariant enough that this changes nothing material, and
# it keeps the assessor's per-frame cost negligible beside the detector's.
_ANALYSIS_WIDTH = 320

# Detection-behaviour signals need a baseline before they mean anything. Until
# the camera has this many healthy samples, only the absolute floors apply -
# which is the honest position on a camera installed five minutes ago.
_BASELINE_MIN_SAMPLES = 200

# How much of the recent past the baseline remembers. Long enough to span normal
# activity, short enough to follow a genuine change in the room.
_BASELINE_WINDOW = 2000


@dataclass(frozen=True)
class SceneMetrics:
    """Raw measurements for one frame, before any judgement is applied."""

    clipped_fraction: float
    rms_contrast: float
    blur_variance: float
    mean_luminance: float
    detection_count: int
    mean_confidence: float | None   # None when nothing was detected


@dataclass(frozen=True)
class SceneVerdict:
    """Whether the frame may be reasoned about, and why not if not.

    ``windowed_confidence`` is reported on every verdict whether or not it
    contributed, because its distribution over real deployments is the thing the
    pilot needs in order to set a threshold at all.
    """

    healthy: bool
    metrics: SceneMetrics
    reasons: tuple[str, ...] = field(default_factory=tuple)
    baseline_ready: bool = False
    windowed_confidence: float | None = None


def measure(bgr, detections=None) -> SceneMetrics:
    """Compute the scene statistics for one frame.

    Args:
        bgr: Frame as an OpenCV BGR array.
        detections: Optional detections for this frame; supplies the
            detection-behaviour signals. Image statistics are computed either way.
    """
    height, width = bgr.shape[:2]
    if width > _ANALYSIS_WIDTH:
        scale = _ANALYSIS_WIDTH / width
        bgr = cv2.resize(bgr, (_ANALYSIS_WIDTH, max(1, int(height * scale))),
                         interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    detections = list(detections or [])
    confidences = [d.confidence for d in detections]

    return SceneMetrics(
        clipped_fraction=float(((gray == 0) | (gray == 255)).mean()),
        rms_contrast=float((gray.astype(np.float32) / 255.0).std()),
        blur_variance=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        mean_luminance=float(gray.mean()),
        detection_count=len(detections),
        mean_confidence=float(np.mean(confidences)) if confidences else None,
    )


class SceneHealthAssessor:
    """Per-camera scene trust, with a baseline that refuses to learn bad frames.

    Args:
        min_rms_contrast: Contrast floor. The one absolute signal that separated
            our degraded clip from working ones.
        min_mean_confidence: Detection-confidence floor. Applies only when
            something was detected - an empty room has no confidence to report
            and must not be judged on one.
        max_clipped_fraction / min_blur_variance / luminance bounds: guards
            against extremes not present in our footage. Set deliberately far
            from observed values; they are not tuned and should not be read as
            calibrated.
        count_collapse_ratio: Detection count below this multiple of the
            camera's own healthy baseline counts as a signal. Never applied
            against zero - see the module docstring.
        required_behaviour_signals: How many detection-behaviour signals must
            fire together. Absolute floors are sufficient alone; behaviour
            signals are noisier and corroborate each other.
    """

    def __init__(
        self,
        min_rms_contrast: float = 0.10,
        min_windowed_confidence: float = 0.55,
        confidence_window: int = 90,
        min_confidence_samples: int = 30,
        max_clipped_fraction: float = 0.15,
        min_blur_variance: float = 20.0,
        min_luminance: float = 15.0,
        max_luminance: float = 240.0,
        count_collapse_ratio: float = 0.4,
        required_soft_signals: int = 2,
    ) -> None:
        self.min_rms_contrast = min_rms_contrast
        self.min_windowed_confidence = min_windowed_confidence
        self.confidence_window = confidence_window
        self.min_confidence_samples = min_confidence_samples
        self.max_clipped_fraction = max_clipped_fraction
        self.min_blur_variance = min_blur_variance
        self.min_luminance = min_luminance
        self.max_luminance = max_luminance
        self.count_collapse_ratio = count_collapse_ratio
        self.required_soft_signals = required_soft_signals

        self._counts: deque[int] = deque(maxlen=_BASELINE_WINDOW)
        self._recent_confidence: deque[float] = deque(maxlen=confidence_window)

    @property
    def baseline_ready(self) -> bool:
        return len(self._counts) >= _BASELINE_MIN_SAMPLES

    @property
    def baseline_count(self) -> float | None:
        return median(self._counts) if self.baseline_ready else None

    def assess(self, metrics: SceneMetrics) -> SceneVerdict:
        """Judge one frame's metrics, then learn from it only if it passed."""
        # Confidence enters the window before judgement: it is an observation of
        # the detector, not a reward for passing, and excluding bad frames from
        # it would make a sustained decline invisible to the very statistic
        # meant to catch one.
        if metrics.mean_confidence is not None:
            self._recent_confidence.append(metrics.mean_confidence)

        windowed = self.windowed_confidence
        extreme = self._extreme_failures(metrics)
        soft = self._soft_failures(metrics, windowed)

        healthy = not extreme and len(soft) < self.required_soft_signals
        reasons = tuple(extreme) + (tuple(soft) if not healthy else ())

        if healthy:
            # Learn only from frames that passed. A baseline fed by degraded
            # frames eventually reports the degradation as normal, which is how
            # slow failures - a dirtying lens, a setting sun - become invisible.
            self._counts.append(metrics.detection_count)

        return SceneVerdict(
            healthy=healthy,
            metrics=metrics,
            reasons=reasons,
            baseline_ready=self.baseline_ready,
            windowed_confidence=windowed,
        )

    @property
    def windowed_confidence(self) -> float | None:
        """Median confidence over the recent window, or None before it fills.

        Median rather than mean: a couple of spurious high-confidence boxes
        should not mask a population that has otherwise collapsed.
        """
        if len(self._recent_confidence) < self.min_confidence_samples:
            return None
        return median(self._recent_confidence)

    def reset(self) -> None:
        self._counts.clear()
        self._recent_confidence.clear()

    # -- internals ---------------------------------------------------------

    def _extreme_failures(self, m: SceneMetrics) -> list[str]:
        """Catastrophes any one of which alone means the frame is unreadable."""
        out = []
        if m.rms_contrast < self.min_rms_contrast:
            out.append(f"contrast {m.rms_contrast:.3f} below {self.min_rms_contrast:.3f}")
        if m.clipped_fraction > self.max_clipped_fraction:
            out.append(f"clipped {m.clipped_fraction:.1%} above {self.max_clipped_fraction:.0%}")
        if m.blur_variance < self.min_blur_variance:
            out.append(f"blur variance {m.blur_variance:.1f} below {self.min_blur_variance:.0f}")
        if not self.min_luminance <= m.mean_luminance <= self.max_luminance:
            out.append(f"luminance {m.mean_luminance:.0f} outside "
                       f"[{self.min_luminance:.0f}, {self.max_luminance:.0f}]")
        return out

    def _soft_failures(self, m: SceneMetrics, windowed: float | None) -> list[str]:
        """Signals too noisy to act on alone; two together are the threshold."""
        out = []
        if windowed is not None and windowed < self.min_windowed_confidence:
            out.append(f"detector observation quality: windowed confidence "
                       f"{windowed:.3f} below {self.min_windowed_confidence:.3f}")

        baseline = self.baseline_count
        if baseline is not None and baseline > 0:
            # Never judged against zero. One child and no adult is a legitimate
            # scene - the exact state the product exists to detect - and a bare
            # low-count rule would raise UNKNOWN when an alert matters most.
            floor = baseline * self.count_collapse_ratio
            if m.detection_count < floor:
                out.append(f"detection count {m.detection_count} below "
                           f"{floor:.1f} ({self.count_collapse_ratio:.0%} of "
                           f"this camera's baseline {baseline:.1f})")
        return out
