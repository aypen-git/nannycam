"""A drawn room and scripted detections, for trying Nannycam without a camera.

Only the picture and the detector are fake. The decision path, alerts, pictures and
dashboard are the ones used with a real camera. No footage of any person is involved.
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from nannycam.config import PipelineConfig
from nannycam.types import Detection, Frame

WIDTH, HEIGHT = 960, 540
LOOP_SECONDS = 75.0
LEAVE, RETURN = 8.0, 52.0

SETTINGS = dict(
    camera_name="Demo room",
    ladder_possible_seconds=3, ladder_probable_seconds=9,
    ladder_confirmed_seconds=20, ladder_escalated_seconds=36,
    adult_enter_window_seconds=4, adult_exit_window_seconds=5,
    detect_fps=5,
)


def demo_config(data_dir: str = "data/demo", **extra) -> PipelineConfig:
    return PipelineConfig(_env_file=None, data_dir=data_dir, **(SETTINGS | extra))


def adult_x(t: float) -> float | None:
    """Horizontal position of the adult ``t`` seconds into the loop."""
    if t < LEAVE:
        return 300.0
    if t < LEAVE + 3:
        return 300.0 + (t - LEAVE) / 3 * (WIDTH - 200)
    if t < RETURN:
        return None
    if t < RETURN + 3:
        return WIDTH + 100 - (t - RETURN) / 3 * (WIDTH - 200)
    return 300.0


class DemoSource:
    """Stands in for a camera."""

    last_error = ""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._start = clock()
        self._index = 0

    def start(self) -> DemoSource:
        self._start = self._clock()
        return self

    def close(self) -> None:
        pass

    @property
    def seconds_since_frame(self) -> float:
        return 0.0

    def read(self, timeout: float = 1.0) -> Frame:
        now = self._clock()
        frame = Frame(self._index, now, draw(now - self._start))
        self._index += 1
        return frame


class DemoDetector:
    """Knows the script. Misses some frames, like a real detector does."""

    def __init__(self, source: DemoSource) -> None:
        self._source = source

    def detect(self, frame: Frame) -> list[Detection]:
        t = (frame.timestamp - self._source._start) % LOOP_SECONDS
        found = []
        if frame.index % 7:
            found.append(Detection("child", 0.78 + 0.08 * math.sin(t), 556, 306, 704, 474))
        x = adult_x(t)
        if x is not None and x < WIDTH and frame.index % 5:
            found.append(Detection("adult", 0.86, max(0, int(x - 80)), 92,
                                   min(WIDTH, int(x + 80)), 488))
        return found


def draw(t: float) -> np.ndarray:
    t %= LOOP_SECONDS
    img = np.full((HEIGHT, WIDTH, 3), (214, 228, 236), np.uint8)
    cv2.rectangle(img, (0, 400), (WIDTH, HEIGHT), (150, 182, 205), -1)
    for x in range(0, WIDTH, 120):
        cv2.line(img, (x, 400), (x - 60, HEIGHT), (135, 168, 192), 2)
    cv2.rectangle(img, (90, 70), (250, 220), (235, 205, 160), -1)
    cv2.rectangle(img, (90, 70), (250, 220), (250, 250, 250), 8)
    cv2.line(img, (170, 70), (170, 220), (250, 250, 250), 6)
    cv2.rectangle(img, (820, 110), (930, 400), (120, 150, 178), -1)
    cv2.circle(img, (838, 262), 6, (60, 80, 100), -1)
    cv2.ellipse(img, (630, 474), (200, 34), 0, 0, 360, (150, 150, 205), -1)

    x = adult_x(t)
    if x is not None:
        walking = LEAVE < t < LEAVE + 3 or RETURN < t < RETURN + 3
        _adult(img, x, math.sin(t * 9) * 18 if walking else 0)
    _child(img, math.sin(t * 2.2) * 5, t)
    noise = np.random.default_rng(int(t * 1000)).integers(-3, 4, img.shape, np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _adult(img, x, swing) -> None:
    x = int(x)
    for side in (-1, 1):
        cv2.line(img, (x + side * 18, 340), (int(x + side * (22 + swing)), 478), (92, 70, 58), 26)
        cv2.line(img, (x + side * 46, 210), (int(x + side * 62 - swing), 325), (150, 178, 222), 18)
    cv2.rectangle(img, (x - 46, 192), (x + 46, 350), (125, 135, 62), -1)
    cv2.circle(img, (x, 146), 42, (150, 178, 222), -1)
    cv2.ellipse(img, (x, 134), (45, 36), 0, 180, 360, (50, 62, 84), -1)


def _child(img, sway, t) -> None:
    x = int(630 + sway)
    for side in (-1, 1):
        cv2.line(img, (630 + side * 14, 448), (630 + side * 52, 464), (160, 120, 80), 22)
        cv2.line(img, (x + side * 26, 402), (x + side * 48, int(428 + 8 * math.sin(t * 4 + side))),
                 (168, 194, 234), 13)
    cv2.ellipse(img, (x, 414), (34, 44), 0, 0, 360, (92, 190, 240), -1)
    cv2.circle(img, (x, 346), 34, (168, 194, 234), -1)
    cv2.ellipse(img, (x, 336), (35, 26), 0, 180, 360, (72, 104, 142), -1)
    for side in (-1, 1):
        cv2.circle(img, (x + side * 12, 350), 4, (50, 50, 60), -1)
    cv2.rectangle(img, (690, 444), (716, 470), (90, 110, 220), -1)
