"""Workbench for the v1 isolation pipeline — every stage, every frame, visible.

Not a demo. This is the instrument you tune the system on, so it is built around
one property: **detection runs once, decisions replay instantly.**

Inference over a clip is the expensive part and it does not depend on any
decision-layer setting. So the detector pass is cached, and every parameter
below it - hysteresis windows, decay rate, ladder thresholds, scene floors -
re-runs the whole decision path from cached detections in milliseconds. Move a
slider, see the credit curve change. That loop is what makes thresholds
tunable by eye rather than by argument, and it matters because every default in
the v1 architecture is reasoned rather than fitted, and the pilot has to replace
them.

The layout follows the data. Per frame the pipeline is::

    detector -> scene health -> tracker -> evidence -> accumulator -> ladder
                     |                                                  |
                camera health                                       verifier

and the Stage-by-stage panel shows exactly that chain for whichever frame is
selected, with the numbers each stage decided on. A state with no visible reason
is untunable: "ABSENT" tells you nothing, "adult seen in 8% of the last 20 s,
needs under 10%" tells you which way to move the threshold.

Run: ``streamlit run inspector.py``
"""

from __future__ import annotations

import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

from nannycam.capture import FileSource, LiveSource, redact  # noqa: E402
from nannycam.config import ConfigError, PipelineConfig, load_config  # noqa: E402
from nannycam.detect import PersonBabyDetector, registry  # noqa: E402
from nannycam.isolation.accumulator import IsolationAccumulator, IsolationStage  # noqa: E402
from nannycam.isolation.evidence import AdultState, AdultStateEstimator  # noqa: E402
from nannycam.isolation.health import CameraHealthMonitor  # noqa: E402
from nannycam.isolation.ladder import EscalationLadder  # noqa: E402
from nannycam.isolation.pipeline import IsolationPipeline  # noqa: E402
from nannycam.isolation.scene import SceneHealthAssessor  # noqa: E402
from nannycam.isolation.verifier import RetrospectiveVerifier  # noqa: E402
from nannycam.tracker import Tracker  # noqa: E402
from nannycam.types import Detection, Frame  # noqa: E402

CHILD_BGR = (212, 234, 94)
ADULT_BGR = (32, 176, 255)

STAGE_COLOR = {
    "IDLE": "#9AA5A0",
    "POSSIBLE": "#3E7A4E",
    "PROBABLE": "#9C6316",
    "CONFIRMED": "#A33A2E",
    "ESCALATED": "#6B1E17",
}
STATE_COLOR = {
    "present": "#2C6A5E",
    "absent": "#A33A2E",
    "unknown": "#6A5F8C",
}


# ---------------------------------------------------------------------------
# Live sources
# ---------------------------------------------------------------------------


@st.cache_data(ttl=30, show_spinner=False)
def list_cameras() -> list[tuple[int, str]]:
    """Capture devices as (index, name), from ffmpeg's AVFoundation enumeration.

    Names here are a *hint*, not a mapping. Three different enumerations exist on
    macOS and they disagree: system_profiler misses virtual and Desk View
    devices entirely, ffmpeg reports AVFoundation's own ordering, and OpenCV's
    index is neither reliably. Selecting "FaceTime HD Camera (index 1)" on this
    machine opens the OBS Virtual Camera.

    So the index is what gets opened and the name only narrows the search. Use
    probe_devices() to see what an index actually shows before trusting it.
    """
    if platform.system() != "Darwin":
        return [(i, f"Camera {i}") for i in range(5)]
    try:
        out = subprocess.run(
            ["ffmpeg", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True, text=True, timeout=15,
        ).stderr
    except (OSError, subprocess.SubprocessError):
        out = ""

    devices: list[tuple[int, str]] = []
    in_video = False
    for line in out.splitlines():
        if "AVFoundation video devices" in line:
            in_video = True
            continue
        if "AVFoundation audio devices" in line:
            break
        if in_video and "] [" in line:
            head, _, name = line.rpartition("] ")
            index = head.rsplit("[", 1)[-1].rstrip("]")
            if index.isdigit():
                devices.append((int(index), name.strip()))
    return devices or [(i, f"Camera {i}") for i in range(5)]


def probe_devices(max_index: int = 6) -> list[tuple[int, bytes | None, str]]:
    """Open each index and grab one frame, so a device can be chosen by sight.

    The only trustworthy way to answer "which index is my iPhone". Every naming
    source on macOS disagrees with OpenCV's indexing, and a thumbnail settles it
    in a way a label cannot.
    """
    results: list[tuple[int, bytes | None, str]] = []
    for index in range(max_index):
        cap = open_source(index)
        try:
            if not cap.isOpened():
                results.append((index, None, "will not open"))
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                results.append((index, None, "opened, no frame"))
                continue
            h, w = frame.shape[:2]
            scaled = cv2.resize(frame, (240, max(1, int(240 * h / w))))
            jpeg = cv2.imencode(".jpg", scaled, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
            results.append((index, jpeg, f"{w}x{h}"))
        finally:
            cap.release()
    return results


def open_source(source: int | str) -> cv2.VideoCapture:
    """Open a camera index or stream URL, preferring AVFoundation on macOS."""
    if isinstance(source, int) and platform.system() == "Darwin":
        cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(source)


# ---------------------------------------------------------------------------
# Phase 1 — the expensive pass, cached
# ---------------------------------------------------------------------------


@dataclass
class Sample:
    """One decoded frame's detector output, independent of every threshold."""

    index: int
    timestamp: float
    detections: list[Detection]
    jpeg: bytes


@st.cache_data(show_spinner=False)
def detect_pass(clip: str, model_path: str, imgsz: int, conf: float, fps: float) -> list[Sample]:
    """Decode and detect once. Cached on everything that could change the result.

    Frames come back JPEG-encoded rather than raw so a long clip does not park
    a gigabyte in the cache - the same reasoning as the production ring buffer.
    """
    detector = PersonBabyDetector(model_path, confidence_threshold=conf, device="cpu")
    source = FileSource(clip, fps)
    total = source.duration

    samples: list[Sample] = []
    progress = st.progress(0.0, text="Running the detector (cached after this)…")
    for frame in source:
        samples.append(
            Sample(
                index=frame.index,
                timestamp=frame.timestamp,   # position in the file, not a count
                detections=list(detector.detect(frame)),
                jpeg=cv2.imencode(".jpg", frame.bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(),
            )
        )
        if total:
            progress.progress(min(1.0, frame.timestamp / total))
    progress.empty()
    return samples


class ReplayDetector:
    """Serves the cached detections back to the pipeline by frame index.

    Lets the real IsolationPipeline run unmodified during replay - the workbench
    exercises production code rather than a parallel copy that could drift from
    it.
    """

    def __init__(self, samples: list[Sample]) -> None:
        self._by_index = {s.index: s.detections for s in samples}

    def detect(self, frame: Frame) -> list[Detection]:
        return list(self._by_index.get(frame.index, []))


# ---------------------------------------------------------------------------
# Phase 2 — the cheap replay, re-runs on every slider move
# ---------------------------------------------------------------------------


def replay(samples: list[Sample], params: dict, fps: float) -> list:
    """Run the real pipeline over cached detections with the current settings."""
    accumulator = IsolationAccumulator(
        decay_k=params["decay_k"],
        child_absent_grace_seconds=params["grace"],
        possible_seconds=params["possible"],
        probable_seconds=params["probable"],
        confirmed_seconds=params["confirmed"],
        escalated_seconds=params["escalated"],
    )
    estimator = AdultStateEstimator(
        enter_window_seconds=params["enter_window"],
        enter_fraction=params["enter_fraction"],
        exit_window_seconds=params["exit_window"],
        exit_fraction=params["exit_fraction"],
    )
    scene = SceneHealthAssessor(
        min_rms_contrast=params["min_contrast"],
        min_windowed_confidence=params["min_conf"],
        required_soft_signals=params["required_signals"],
    )
    detector = ReplayDetector(samples)
    pipeline = IsolationPipeline(
        detector,
        verifier=RetrospectiveVerifier(detector, min_frames=params["verifier_min_frames"])
        if params["verify"]
        else None,
        fps=fps,
        buffer_seconds=max(60.0, len(samples) / fps + 1),
        accumulator=accumulator,
        estimator=estimator,
        scene_assessor=scene,
        tracker=Tracker(
            max_age_frames=params["track_age"],
            class_switch_penalty=params["class_penalty"],
        ),
        ladder=EscalationLadder(demote_to_seconds=params["possible"] * 0.99),
        health_monitor=CameraHealthMonitor(unreadable_seconds=params["unreadable"]),
        async_verification=False,
        jpeg_quality=None,
    )

    outputs = []
    for sample in samples:
        bgr = cv2.imdecode(np.frombuffer(sample.jpeg, np.uint8), cv2.IMREAD_COLOR)
        out = pipeline.process(Frame(sample.index, sample.timestamp, bgr))
        outputs.append((out, estimator.observed_fractions()))
    pipeline.close()
    return outputs


def to_frame(outputs) -> pd.DataFrame:
    rows = []
    for out, (enter_frac, exit_frac) in outputs:
        rows.append({
            "t": out.timestamp,
            "index": out.frame_index,
            "credit": out.credit_seconds,
            "stage": out.stage.name,
            "state": out.adult_state.value,
            "healthy": out.scene_healthy,
            "child": out.child_present,
            "evidence": out.adult_evidence,
            "raw": out.raw_detection_count,
            "tracked": len(out.detections),
            "wconf": out.windowed_confidence,
            "enter_frac": enter_frac,
            "exit_frac": exit_frac,
            "accruing": out.accruing,
            "frozen": out.frozen,
            "alerts": len(out.alerts),
            "health": len(out.health_alerts),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def band(df: pd.DataFrame, column: str, colors: dict, title: str) -> alt.Chart:
    """A horizontal state band over time — the shape of an episode at a glance."""
    step = (df["t"].iloc[1] - df["t"].iloc[0]) if len(df) > 1 else 0.2
    data = df[["t", column]].copy()
    data["t2"] = data["t"] + step
    return (
        alt.Chart(data)
        .mark_rect()
        .encode(
            x=alt.X("t:Q", title=None, scale=alt.Scale(nice=False)),
            x2="t2:Q",
            color=alt.Color(
                f"{column}:N",
                scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                legend=alt.Legend(orient="right", title=None),
            ),
            tooltip=["t:Q", f"{column}:N"],
        )
        .properties(height=44, title=title)
    )


def credit_chart(df: pd.DataFrame, params: dict) -> alt.Chart:
    line = (
        alt.Chart(df)
        .mark_area(line={"color": "#2C6A5E"}, color="#2C6A5E", opacity=0.18)
        .encode(
            x=alt.X("t:Q", title="seconds"),
            y=alt.Y("credit:Q", title="isolation credit (s)"),
            tooltip=["t:Q", "credit:Q", "stage:N"],
        )
    )
    rules = []
    for name, key, color in (
        ("possible", "possible", "#3E7A4E"),
        ("probable", "probable", "#9C6316"),
        ("confirmed", "confirmed", "#A33A2E"),
        ("escalated", "escalated", "#6B1E17"),
    ):
        value = params[key]
        if value <= df["credit"].max() * 1.6 or value <= 60:
            rules.append(
                alt.Chart(pd.DataFrame({"y": [value], "label": [name]}))
                .mark_rule(strokeDash=[4, 4], color=color)
                .encode(y="y:Q")
            )
    return alt.layer(line, *rules).properties(height=230)


def draw(bgr: np.ndarray, out, scale: float = 1.0) -> np.ndarray:
    """Annotate a frame with what the pipeline saw and decided.

    Every dimension scales with frame width. A fixed 2px border is fine on a
    640px clip and invisible on a 1920px camera feed: shown in a 700px panel it
    renders at 0.73px and aliases away, which is why live inference looked as
    though it were detecting nothing.
    """
    img = bgr.copy()
    height, width = img.shape[:2]
    unit = max(1, round(width / 640))
    thickness = 2 * unit
    font_scale = 0.45 * unit
    corner = max(12, width // 28)

    for det in out.detections:
        color = CHILD_BGR if det.class_name == "child" else ADULT_BGR
        x1, y1, x2, y2 = det.x1, det.y1, det.x2, det.y2

        # A light full box plus heavy corner brackets: the box says where, the
        # brackets stay readable once the panel scales the image down.
        cv2.rectangle(img, (x1, y1), (x2, y2), color, max(1, unit))
        for cx, dx in ((x1, 1), (x2, -1)):
            for cy, dy in ((y1, 1), (y2, -1)):
                cv2.line(img, (cx, cy), (cx + dx * corner, cy), color, thickness)
                cv2.line(img, (cx, cy), (cx, cy + dy * corner), color, thickness)

        label = f"{det.class_name} {det.confidence:.2f}"
        if det.track_id is not None:
            label = f"#{det.track_id} {label}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, unit)
        pad = 4 * unit
        chip_top = max(0, y1 - th - 2 * pad)
        cv2.rectangle(img, (x1, chip_top), (x1 + tw + 2 * pad, chip_top + th + 2 * pad),
                      color, -1)
        cv2.putText(img, label, (x1 + pad, chip_top + th + pad // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (20, 20, 20), unit, cv2.LINE_AA)

    banner = f"{out.stage.name}   credit {out.credit_seconds:5.1f}s   adult {out.adult_state.value}"
    if not out.scene_healthy:
        banner += "   [SCENE UNREADABLE]"
    bar = max(24, int(34 * unit * 0.8))
    cv2.rectangle(img, (0, 0), (width, bar), (24, 24, 24), -1)
    if out.stage.name != "IDLE":
        # A stripe in the stage colour, so escalation is visible without reading.
        cv2.rectangle(img, (0, 0), (max(4, 6 * unit), bar), (46, 58, 163), -1)
    cv2.putText(img, banner, (10 * unit, int(bar * 0.7)), cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * unit, (240, 240, 240), unit, cv2.LINE_AA)

    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def stage_panel(out, fractions, params: dict) -> None:
    """The chain, in order, with what each stage actually decided on."""
    enter_frac, exit_frac = fractions

    def pct(value):
        return "—" if value is None else f"{value:.0%}"

    detected = ", ".join(
        f"{d.class_name} {d.confidence:.2f}" for d in out.detections
    ) or "nothing"

    if out.adult_state is AdultState.PRESENT:
        why = f"adult seen in {pct(enter_frac)} of last {params['enter_window']:.0f}s ≥ {params['enter_fraction']:.0%}"
    elif out.adult_state is AdultState.ABSENT:
        missing = None if exit_frac is None else 1 - exit_frac
        why = f"adult missing in {pct(missing)} of last {params['exit_window']:.0f}s ≥ {params['exit_fraction']:.0%}"
    else:
        why = "neither condition met — holding"

    if out.frozen:
        credit_note = "frozen (scene unknown, child unseen, or stream gap)"
    elif out.accruing:
        credit_note = "accruing at real time"
    elif out.adult_state is AdultState.PRESENT:
        credit_note = f"decaying at {params['decay_k']:.0f}× real time"
    else:
        credit_note = "idle"

    rows = [
        ("1 · Detector", f"{out.raw_detection_count} raw → {detected}"),
        ("2 · Scene health",
         ("healthy" if out.scene_healthy else "DEGRADED — " + "; ".join(out.scene_reasons))
         + (f"   (windowed conf {out.windowed_confidence:.3f})" if out.windowed_confidence else "")),
        ("3 · Tracker", f"{len(out.detections)} tracks: "
                        + (", ".join(f"#{d.track_id}={d.class_name}" for d in out.detections) or "none")),
        ("4 · Adult evidence", f"{out.adult_state.value.upper()} — {why}"),
        ("5 · Accumulator", f"credit {out.credit_seconds:.1f}s — {credit_note}"),
        ("6 · Ladder", out.stage.name + (
            f" — {len(out.alerts)} alert(s)" if out.alerts else " — no action")),
        ("7 · Verifier",
         ("pending" if out.verification_pending else
          (out.verification.outcome.value.upper() if out.verification else "idle"))),
        ("8 · Camera health",
         f"{len(out.health_alerts)} event(s)" if out.health_alerts else "ok"),
    ]
    # Rendered as markdown rather than a dataframe: the reasoning column is the
    # whole point of this panel and a table truncates it to a tooltip.
    lines = ["| Stage | What it decided |", "|---|---|"]
    lines += [f"| **{name}** | {detail} |" for name, detail in rows]
    st.markdown("\n".join(lines))
    if out.notes:
        st.markdown("**Notes**")
        for note in out.notes:
            st.caption(f"· {note}")


# ---------------------------------------------------------------------------
# Live mode
# ---------------------------------------------------------------------------


def build_pipeline(detector, params: dict, fps: float, buffer_seconds: float, label: str):
    """The same construction the replay path uses, so the two cannot diverge."""
    return IsolationPipeline(
        detector,
        verifier=RetrospectiveVerifier(detector, min_frames=params["verifier_min_frames"])
        if params["verify"] else None,
        fps=fps,
        buffer_seconds=buffer_seconds,
        source_label=label,
        accumulator=IsolationAccumulator(
            decay_k=params["decay_k"],
            child_absent_grace_seconds=params["grace"],
            possible_seconds=params["possible"],
            probable_seconds=params["probable"],
            confirmed_seconds=params["confirmed"],
            escalated_seconds=params["escalated"],
        ),
        estimator=AdultStateEstimator(
            enter_window_seconds=params["enter_window"],
            enter_fraction=params["enter_fraction"],
            exit_window_seconds=params["exit_window"],
            exit_fraction=params["exit_fraction"],
        ),
        scene_assessor=SceneHealthAssessor(
            min_rms_contrast=params["min_contrast"],
            min_windowed_confidence=params["min_conf"],
            required_soft_signals=params["required_signals"],
        ),
        tracker=Tracker(
            max_age_frames=params["track_age"],
            class_switch_penalty=params["class_penalty"],
        ),
        ladder=EscalationLadder(demote_to_seconds=params["possible"] * 0.99, source_label=label),
        health_monitor=CameraHealthMonitor(
            unreadable_seconds=params["unreadable"], source_label=label
        ),
        async_verification=True,
    )


def open_writer(path: Path, width: int, height: int, fps: float):
    """A VideoWriter, preferring H.264 so the file plays in a browser.

    avc1 is not always present in a given OpenCV build, and a VideoWriter that
    fails to open returns silently rather than raising -- so the fallback is
    checked rather than assumed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*codec), max(1.0, fps), (width, height)
        )
        if writer.isOpened():
            return writer, codec
        writer.release()
    return None, None


def save_correction(root: Path, index: int, bgr, out) -> None:
    """Write one frame plus its predictions, ready for correction in Label Studio.

    Predictions are saved in YOLO format so an annotator adjusts existing boxes
    rather than drawing from scratch, and the frames worth keeping are precisely
    the ones the model got wrong -- which is why this saves what the model
    *said* rather than nothing at all.
    """
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    stem = f"live_{index:06d}"
    cv2.imwrite(str(root / "images" / f"{stem}.jpg"), bgr,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    height, width = bgr.shape[:2]
    lines = []
    for det in out.detections:
        cls = 0 if det.class_name == "child" else 1
        cx = (det.x1 + det.x2) / 2 / width
        cy = (det.y1 + det.y2) / 2 / height
        w = (det.x2 - det.x1) / width
        h = (det.y2 - det.y1) / height
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    (root / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def render_live(source: int | str, label: str, p: dict) -> None:
    """Stream a live source through the pipeline, exactly as production would.

    This is the only path that exercises real streaming: variable frame arrival,
    inference that may not keep up with the camera, and a ring buffer filling in
    real time. Everything else in this workbench replays a file.

    It runs until stopped and survives a camera that drops out, but it lives in a
    browser tab and sends nothing. Watching a real child is ``nannycam run``.
    """
    camera = LiveSource(str(source)).start()
    with st.spinner(f"Opening {label}"):
        first = camera.read(timeout=15.0)
    if first is None:
        camera.close()
        st.error(f"Could not open **{label}**.")
        if platform.system() == "Darwin":
            st.markdown(
                "On macOS this is almost always a permissions grant, not a broken "
                "device. The app running Streamlit (Terminal, iTerm, or your IDE) "
                "needs camera access:\n\n"
                "**System Settings → Privacy & Security → Camera**, enable the app, "
                "then fully quit and reopen it — the grant is only picked up on "
                "launch.\n\n"
                "For an iPhone specifically: same Apple ID, Wi-Fi and Bluetooth on, "
                "and the phone locked with its rear camera facing the scene."
            )
        return

    detector = PersonBabyDetector(
        str(p["model"].path), confidence_threshold=p["conf"], device="cpu"
    )
    pipeline = build_pipeline(detector, p, p["fps"], 600.0, label)

    # Placeholders, not the columns themselves. Calling .metric() on a column
    # appends a new element every frame; only an st.empty() swaps its content in
    # place, and without these the page grows a fresh metrics row per frame.
    head = [column.empty() for column in st.columns(5)]
    slot_frame, slot_panel = st.columns([3, 4])
    frame_box, panel_box = slot_frame.empty(), slot_panel.empty()
    chart_box, event_box = st.empty(), st.empty()

    capture_root = None
    session_root = None
    if p.get("capture") or p.get("record_raw") or p.get("record_annotated"):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        session_root = Path(p["capture_dir"]).expanduser() / f"session-{stamp}"
    if p.get("capture"):
        capture_root = session_root
        st.info(f"Saving frames and predictions to `{capture_root}`")
    raw_writer = annotated_writer = None

    history: list[dict] = []
    events: list[dict] = []
    started = time.monotonic()
    index = 0
    interval = 1.0 / p["fps"]
    next_due = started
    offline_box = st.empty()

    st.caption(
        "Use the **Stop** control in the Streamlit toolbar (top right) to end early. "
        "Achieved FPS below is what inference actually managed — if it sits well "
        "under the target, the detector is the bottleneck, not the camera."
    )

    try:
        while True:
            time.sleep(max(0.0, next_due - time.monotonic()))
            next_due = max(next_due + interval, time.monotonic())
            frame = camera.read(timeout=1.0)
            if frame is None:
                if camera.seconds_since_frame > 5:
                    offline_box.error(f"No picture ({camera.last_error}). Reconnecting…")
                continue
            offline_box.empty()

            bgr = frame.bgr
            elapsed = frame.timestamp - started
            out = pipeline.process(Frame(index=index, timestamp=elapsed, bgr=bgr))
            index += 1

            if capture_root is not None:
                save_correction(capture_root, index, bgr, out)

            annotated = draw(bgr, out)
            if session_root is not None and raw_writer is None and p.get("record_raw"):
                h, w = bgr.shape[:2]
                raw_writer, codec = open_writer(session_root / "raw.mp4", w, h, p["fps"])
                if raw_writer is None:
                    st.warning("Could not open a video writer; recording disabled.")
            if session_root is not None and annotated_writer is None and p.get("record_annotated"):
                h, w = annotated.shape[:2]
                annotated_writer, _ = open_writer(
                    session_root / "annotated.mp4", w, h, p["fps"]
                )
            if raw_writer is not None:
                raw_writer.write(bgr)
            if annotated_writer is not None:
                # draw() returns RGB for Streamlit; VideoWriter wants BGR back.
                annotated_writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

            history.append({"t": elapsed, "credit": out.credit_seconds})
            del history[:-3000]
            del events[:-100]
            for alert in out.alerts:
                events.append({"t": f"{elapsed:.1f}s", "kind": f"tier {alert.tier}",
                               "detail": alert.message})
            for alert in out.health_alerts:
                events.append({"t": f"{elapsed:.1f}s", "kind": alert.kind.value,
                               "detail": alert.message})

            # Ignore the first sample: elapsed is ~0 there, so the division
            # reports an FPS the camera never delivered.
            achieved = index / elapsed if elapsed > 0.5 else float("nan")
            head[0].metric("Elapsed", f"{elapsed:.0f}s")
            head[1].metric(
                "Achieved FPS",
                "—" if achieved != achieved else f"{achieved:.1f}",
                f"target {p['fps']:.0f}",
                delta_color="off",
            )
            head[2].metric("Credit", f"{out.credit_seconds:.1f}s")
            head[3].metric("Stage", out.stage.name)
            head[4].metric("Alerts", sum(e["kind"].startswith("tier") for e in events))

            frame_box.image(annotated, use_container_width=True)
            with panel_box.container():
                stage_panel(out, pipeline.estimator.observed_fractions(), p)
            if len(history) % 5 == 0:
                chart_box.altair_chart(
                    credit_chart(pd.DataFrame(history).assign(stage=out.stage.name), p),
                    use_container_width=True,
                )
            if events:
                event_box.dataframe(pd.DataFrame(events[-12:]), hide_index=True,
                                    use_container_width=True)
    finally:
        camera.close()
        pipeline.close()
        for writer in (raw_writer, annotated_writer):
            if writer is not None:
                writer.release()
    st.success(f"Stopped after {index} frames.")
    if capture_root is not None and index:
        st.markdown(
            f"Frames and predicted labels in `{capture_root}` — correct the boxes "
            "there and fold the session into the training set."
        )
    if session_root is not None and (raw_writer or annotated_writer) and index:
        written = []
        if raw_writer is not None:
            written.append(f"`{session_root / 'raw.mp4'}` (unannotated — use this for training)")
        if annotated_writer is not None:
            written.append(f"`{session_root / 'annotated.mp4'}` (boxes burnt in — for review)")
        st.markdown("Recorded: " + ", ".join(written))
        achieved = index / max(1e-6, time.monotonic() - started)
        if abs(achieved - p["fps"]) / p["fps"] > 0.2:
            st.caption(
                f"Written at {p['fps']:.0f} fps but captured at about "
                f"{achieved:.1f} fps, so playback runs fast. Irrelevant if you are "
                "extracting frames for training; fix the container with "
                f"`ffmpeg -r {achieved:.2f} -i raw.mp4 -c copy fixed.mp4` if it matters."
            )


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


def _within(value: float, low: float, high: float) -> float:
    return float(min(high, max(low, value)))


def settings() -> PipelineConfig:
    """Sliders start where the monitor is set, so the two agree until you move one."""
    try:
        return load_config()
    except ConfigError as exc:
        st.sidebar.warning(f"Using defaults. {exc}")
        return PipelineConfig(_env_file=None)


def sidebar() -> dict:
    cfg = settings()
    st.sidebar.header("Source")
    mode = st.sidebar.radio(
        "Mode", ["Recorded clip", "Live camera / RTSP"],
        help="Recorded replays instantly as you tune. Live streams in real time "
             "and is the only path that exercises real streaming behaviour.",
    )

    clip, live_source, live_label = None, None, ""
    if mode == "Recorded clip":
        try:
            from model_training import config as tconfig

            presets = [Path(c) for c in tconfig.ISOLATION_EVAL_CLIPS if Path(c).is_file()]
        except Exception:
            presets = []

        uploaded = st.sidebar.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"])
        if uploaded is not None:
            tmp = Path(tempfile.gettempdir()) / Path(uploaded.name).name
            tmp.write_bytes(uploaded.getbuffer())
            clip = tmp
        elif presets:
            clip = st.sidebar.selectbox(
                "or an evaluation clip", presets, format_func=lambda p: p.stem[:38]
            )
    else:
        kind = st.sidebar.radio("Feed", ["Attached camera", "RTSP / HTTP stream"])
        if kind == "Attached camera":
            cameras = list_cameras()
            names = {i: n for i, n in cameras}
            index = st.sidebar.number_input(
                "Device index", min_value=0, max_value=9,
                value=min((i for i, _ in cameras), default=0), step=1,
            )
            live_source = int(index)
            live_label = names.get(live_source, f"index {live_source}")
            st.sidebar.caption(
                "Reported names, which may not match what an index opens:\n"
                + "\n".join(f"- `{i}` {n}" for i, n in cameras)
            )
            st.sidebar.warning(
                "macOS names and OpenCV indices disagree. Use **Identify cameras** "
                "on the main panel to see what each index actually shows."
            )
        else:
            url = st.sidebar.text_input("Stream URL", value="rtsp://")
            live_source, live_label = url, redact(url)
        with st.sidebar.expander("Capture for training", expanded=False):
            capture = st.checkbox("Save frames + predictions", value=False)
            st.caption(
                "Writes each frame with the model's own boxes in YOLO format, so "
                "an annotator corrects rather than draws. The frames worth keeping "
                "are the ones the model got wrong."
            )
            try:
                from model_training import config as _c

                default_dir = str(_c.DATA_ROOT_EXTERNAL / "raw" / "corrections")
            except Exception:
                default_dir = str(Path.home() / "nannycam-corrections")
            record_raw = st.checkbox("Record video (unannotated)", value=False)
            record_annotated = st.checkbox("Also record with boxes burnt in", value=False)
            st.caption(
                "Unannotated is the training asset — burnt-in boxes are the "
                "model's guesses and would poison a future label pass."
            )
            capture_dir = st.text_input("Folder", value=default_dir)

    st.sidebar.header("Model")
    choices = registry.available()
    preferred = registry.default()
    default_index = next(
        (i for i, c in enumerate(choices) if preferred and c.key == preferred.key), 0
    )
    model = st.sidebar.selectbox(
        "Checkpoint", choices, index=default_index, format_func=lambda c: c.label
    ) if choices else None
    if model:
        st.sidebar.caption(f"{model.note}  ·  inference at {model.imgsz}px")

    fps = st.sidebar.slider("Sample rate (fps)", 1.0, 10.0, 5.0, 1.0)
    conf = st.sidebar.slider("Detector confidence", 0.10, 0.90, 0.35, 0.05)
    st.sidebar.caption("Changing these two re-runs inference. Everything below replays instantly.")

    p = {
        "clip": clip, "model": model, "fps": fps, "conf": conf,
        "mode": mode, "live_source": live_source, "live_label": live_label,
        "capture": locals().get("capture", False),
        "capture_dir": locals().get("capture_dir", ""),
        "record_raw": locals().get("record_raw", False),
        "record_annotated": locals().get("record_annotated", False),
    }

    with st.sidebar.expander("Adult evidence (hysteresis)", expanded=True):
        p["enter_window"] = st.slider("Enter window (s)", 2.0, 60.0, 10.0, 1.0)
        p["enter_fraction"] = st.slider("Enter fraction", 0.1, 1.0, 0.5, 0.05)
        p["exit_window"] = st.slider("Exit window (s)", 2.0, 60.0, 20.0, 1.0)
        p["exit_fraction"] = st.slider("Exit fraction", 0.1, 1.0, 0.9, 0.05)
        if (1 - p["exit_fraction"]) >= p["enter_fraction"]:
            st.error("No hysteresis band: both conditions can hold at once.")

    with st.sidebar.expander("Isolation accumulator", expanded=True):
        p["decay_k"] = st.slider("Decay K (× real time)", 1.0, 30.0, 6.0, 1.0)
        st.caption(f"10s of adult presence erases {p['decay_k'] * 10:.0f}s of credit.")
        p["grace"] = st.slider("Child-absent grace (s)", 1.0, 120.0, 30.0, 1.0)

    with st.sidebar.expander("Escalation ladder", expanded=True):
        p["possible"] = st.slider("POSSIBLE (s)", 1.0, 300.0, _within(cfg.ladder_possible_seconds, 1, 300), 0.5)
        p["probable"] = st.slider("PROBABLE (s)", 2.0, 900.0, _within(cfg.ladder_probable_seconds, 2, 900), 1.0)
        p["confirmed"] = st.slider("CONFIRMED (s)", 3.0, 1800.0, _within(cfg.ladder_confirmed_seconds, 3, 1800), 1.0)
        p["escalated"] = st.slider("ESCALATED (s)", 4.0, 3600.0, _within(cfg.ladder_escalated_seconds, 4, 3600), 1.0)
        rungs = [p["possible"], p["probable"], p["confirmed"], p["escalated"]]
        if any(b <= a for a, b in zip(rungs, rungs[1:])):
            st.error("Ladder thresholds must strictly increase.")

    with st.sidebar.expander("Scene health"):
        p["min_contrast"] = st.slider("Min RMS contrast", 0.0, 0.4, 0.10, 0.01)
        p["min_conf"] = st.slider("Min windowed confidence", 0.0, 0.95, 0.55, 0.05)
        p["required_signals"] = st.slider("Soft signals to degrade", 1, 3, 2, 1)

    with st.sidebar.expander("Tracker"):
        p["track_age"] = st.slider("Max coast age (frames)", 1, 60, 10, 1)
        p["class_penalty"] = st.slider("Class-switch penalty", 0.0, 1.0, 0.2, 0.05)

    with st.sidebar.expander("Verifier & health"):
        p["verify"] = st.checkbox("Run retrospective verification", value=True)
        p["verifier_min_frames"] = st.slider("Verifier min frames", 3, 60, 15, 1)
        p["unreadable"] = st.slider("Camera-unreadable alert (s)", 10.0, 600.0, 300.0, 10.0)

    return p


def main() -> None:
    st.set_page_config(page_title="Isolation Workbench", page_icon="👁️", layout="wide")
    st.title("Isolation v1 — workbench")

    p = sidebar()
    if p["model"] is None:
        st.error("No checkpoints found in models/. Run model_training.consolidate_models.")
        return

    if p["mode"] == "Live camera / RTSP":
        st.caption(
            f"Live from **{p['live_label']}** — the only path that exercises real "
            "streaming: variable frame arrival, inference that may not keep up, and a "
            "ring buffer filling in real time."
        )
        start, identify = st.columns([1, 1])
        go = start.button("Start live run", type="primary")
        if identify.button("Identify cameras"):
            with st.spinner("Opening each index in turn…"):
                probes = probe_devices()
            names = dict(list_cameras())
            st.caption(
                "One frame from each index. Whichever picture is your iPhone, that "
                "is the index to use — the reported name may say otherwise."
            )
            for row in range(0, len(probes), 3):
                for column, (index, jpeg, note) in zip(
                    st.columns(3), probes[row:row + 3]
                ):
                    label = names.get(index, "unknown")
                    if jpeg is None:
                        column.markdown(f"**index {index}** — {label}")
                        column.info(note)
                    else:
                        column.image(jpeg, caption=f"index {index} · {label} · {note}",
                                     use_container_width=True)
        if go:
            render_live(p["live_source"], p["live_label"], p)
        elif not identify:
            st.info("Set your parameters in the sidebar, then start the run.")
        return

    if p["clip"] is None:
        st.info("Upload a video or pick an evaluation clip in the sidebar to begin.")
        return

    samples = detect_pass(
        str(p["clip"]), str(p["model"].path), p["model"].imgsz, p["conf"], p["fps"]
    )
    if not samples:
        st.error("No frames decoded from that clip.")
        return

    outputs = replay(samples, p, p["fps"])
    df = to_frame(outputs)

    alerts = [(o.timestamp, a) for o, _ in outputs for a in o.alerts]
    health = [(o.timestamp, a) for o, _ in outputs for a in o.health_alerts]
    verdicts = [(o.timestamp, o.verification) for o, _ in outputs if o.verification]

    cols = st.columns(6)
    cols[0].metric("Frames", len(df))
    cols[1].metric("Duration", f"{df['t'].iloc[-1]:.0f}s")
    cols[2].metric("Peak credit", f"{df['credit'].max():.1f}s")
    order = list(STAGE_COLOR)
    cols[3].metric("Highest stage", max(df["stage"], key=order.index))
    cols[4].metric("Alerts", len(alerts))
    cols[5].metric("Scene degraded", f"{(~df['healthy']).mean():.0%}")

    st.altair_chart(credit_chart(df, p), use_container_width=True)
    st.altair_chart(
        alt.vconcat(
            band(df, "stage", STAGE_COLOR, "Escalation stage"),
            band(df, "state", STATE_COLOR, "Adult state"),
        ).resolve_scale(color="independent"),
        use_container_width=True,
    )

    tab_frame, tab_events, tab_signals, tab_data = st.tabs(
        ["Frame inspector", "Events", "Signals", "Raw data"]
    )

    with tab_frame:
        idx = st.slider("Frame", 0, len(samples) - 1, min(len(samples) - 1, len(samples) // 2))
        out, fractions = outputs[idx]
        left, right = st.columns([3, 4])
        with left:
            bgr = cv2.imdecode(np.frombuffer(samples[idx].jpeg, np.uint8), cv2.IMREAD_COLOR)
            st.image(draw(bgr, out), use_container_width=True,
                     caption=f"t={out.timestamp:.1f}s  ·  frame {out.frame_index}")
        with right:
            st.markdown("**Stage by stage, for this frame**")
            stage_panel(out, fractions, p)

    with tab_events:
        if alerts:
            st.markdown("**Isolation alerts**")
            st.dataframe(pd.DataFrame([
                {"t": f"{t:.1f}s", "tier": a.tier, "stage": a.stage.name,
                 "credit": f"{a.credit_seconds:.1f}s", "confidence": a.confidence.value,
                 "message": a.message}
                for t, a in alerts
            ]), hide_index=True, use_container_width=True)
        else:
            st.success("No isolation alerts fired with these settings.")

        if verdicts:
            st.markdown("**Verification**")
            st.dataframe(pd.DataFrame([
                {"t": f"{t:.1f}s", "outcome": v.outcome.value, "frames": v.frames_examined,
                 "degraded": f"{v.degraded_fraction:.0%}",
                 "hindsight only": v.hindsight_only, "notes": " · ".join(v.notes)}
                for t, v in verdicts
            ]), hide_index=True, use_container_width=True)

        if health:
            st.markdown("**Camera health**")
            st.dataframe(pd.DataFrame([
                {"t": f"{t:.1f}s", "kind": a.kind.value, "message": a.message}
                for t, a in health
            ]), hide_index=True, use_container_width=True)

        notes = [(o.timestamp, n) for o, _ in outputs for n in o.notes]
        if notes:
            st.markdown("**Pipeline notes**")
            st.dataframe(pd.DataFrame(
                [{"t": f"{t:.1f}s", "note": n} for t, n in notes]
            ), hide_index=True, use_container_width=True)

    with tab_signals:
        st.caption("The raw signals each stage decided on. Detector output is fixed; "
                   "everything else moves with the sidebar.")
        st.altair_chart(
            alt.Chart(df).transform_fold(
                ["evidence", "enter_frac", "exit_frac"], as_=["signal", "value"]
            ).mark_line().encode(
                x=alt.X("t:Q", title="seconds"),
                y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("signal:N", legend=alt.Legend(orient="top", title=None)),
            ).properties(height=200),
            use_container_width=True,
        )
        st.altair_chart(
            alt.Chart(df).transform_fold(["raw", "tracked"], as_=["series", "count"])
            .mark_line().encode(
                x=alt.X("t:Q", title="seconds"),
                y=alt.Y("count:Q", title="detections"),
                color=alt.Color("series:N", legend=alt.Legend(orient="top", title=None)),
            ).properties(height=160),
            use_container_width=True,
        )

    with tab_data:
        st.dataframe(df, use_container_width=True, height=460)
        st.download_button("Download as CSV", df.to_csv(index=False),
                           file_name=f"{Path(str(p['clip'])).stem}_replay.csv")


if __name__ == "__main__":
    main()
