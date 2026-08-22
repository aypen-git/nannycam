"""Streamlit workbench for the baby-alone (isolation) detector.

Dev tool to eyeball and tune the Stage-1 anchor feature: is a baby alone in the
room, with no adult, for longer than a configurable duration?

* **Upload mode (dev)** — drop in a clip, scrub frames, watch presence + the
  isolation timer, and see the alert banner fire. Detection runs once and is
  cached, so moving the duration sliders re-evaluates instantly.
* **Live mode (prod-shaped)** — point it at an RTSP URL or webcam index and it
  runs the exact same detection code as a real-time loop, firing the notifier
  (banner now; Telegram/webhook via AlertDispatcher when credentials are set).

Run: ``streamlit run inspector.py``
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

from nannycam.alerts import AlertDispatcher  # noqa: E402
from nannycam.baby_alone import (  # noqa: E402
    BabyAloneStatus,
    evaluate_isolation,
    run_presence,
    stream_baby_alone,
)
from nannycam.config import ConfigError, PipelineConfig, load_config  # noqa: E402
from nannycam.detect import PersonBabyDetector  # noqa: E402
from nannycam.detect import registry  # noqa: E402
from nannycam.notify import BabyAloneAlert, BabyAloneNotifier  # noqa: E402

_BABY_COLOR_BGR = (212, 234, 94)   # cyan-green
_ADULT_COLOR_BGR = (32, 176, 255)  # amber


def _default_config() -> PipelineConfig:
    try:
        return load_config()
    except ConfigError:
        return PipelineConfig.model_construct()


def _tmp_path(uploaded) -> Path:
    key = f"_tmp_{uploaded.file_id}"
    if key not in st.session_state:
        suffix = Path(uploaded.name).suffix or ".mp4"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(uploaded.getvalue())
        tmp.close()
        st.session_state[key] = tmp.name
    return Path(st.session_state[key])


def _probe(path: Path) -> tuple[int, float]:
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    cap.release()
    return total, fps


def _frame_at(path: Path, index: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, bgr = cap.read()
    cap.release()
    return bgr if ok else None


def _draw_boxes(bgr: np.ndarray, status: BabyAloneStatus) -> np.ndarray:
    canvas = bgr.copy()
    for d in status.detections:
        color = _BABY_COLOR_BGR if d.class_name == "child" else _ADULT_COLOR_BGR
        cv2.rectangle(canvas, (d.x1, d.y1), (d.x2, d.y2), color, 2)
        label = f"{d.class_name} {d.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(d.y1, th + 6)
        cv2.rectangle(canvas, (d.x1, ty - th - 6), (d.x1 + tw + 6, ty), color, -1)
        cv2.putText(canvas, label, (d.x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (10, 10, 10), 1, cv2.LINE_AA)
    return canvas


def _annotated_video(path: Path, statuses: list, fps: float, skip: int, out_path: Path) -> Path | None:
    """Render the detected frames into a playable MP4 with boxes and status burnt in.

    Written at the *sampled* rate (fps/skip) rather than the source rate, so the
    clip runs in real time: only every Nth frame was ever analysed, and stretching
    them to the original frame rate would imply detections we never made.

    avc1 (H.264) specifically - OpenCV will happily write mp4v, but browsers
    mostly refuse to play it, which looks like a broken player rather than a
    codec problem.
    """
    first = _frame_at(path, statuses[0].frame_index)
    if first is None:
        return None
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"avc1"), max(fps / max(skip, 1), 1.0), (width, height)
    )
    if not writer.isOpened():
        return None

    cap = cv2.VideoCapture(str(path))
    try:
        for status in statuses:
            cap.set(cv2.CAP_PROP_POS_FRAMES, status.frame_index)
            ok, bgr = cap.read()
            if not ok:
                continue
            frame = _draw_boxes(bgr, status)
            if status.alone:
                label = f"ALONE {status.isolation_elapsed_seconds:.0f}s"
                colour = (60, 60, 255)
            elif status.baby_present:   # feature vocabulary; the CLASS is "child"
                label = "child + adult" if status.adult_present else "child"
                colour = (80, 220, 80)
            else:
                label = "adult only" if status.adult_present else "no one"
                colour = (200, 200, 200)
            # Scale the overlay to the frame, not to fixed pixels. Our clips run
            # from 356x640 portrait to 1920x1080, and a 34px bar with 0.7 font is
            # unreadably small on one and cartoonishly large on the other.
            scale = max(0.35, min(1.0, width / 1000))
            bar_h = max(18, int(28 * scale) + 8)
            cv2.rectangle(frame, (0, 0), (width, bar_h), (0, 0, 0), -1)
            cv2.putText(frame, f"{status.frame_index:>5}  {label}",
                        (int(8 * scale) + 2, bar_h - int(8 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, scale * 0.7, colour,
                        max(1, int(2 * scale)), cv2.LINE_AA)
            writer.write(frame)
    finally:
        cap.release()
        writer.release()
    return out_path if out_path.exists() and out_path.stat().st_size > 0 else None


def _status_line(status: BabyAloneStatus, tier1_s: float, tier2_s: float) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("baby_present", "yes" if status.baby_present else "no")
    c2.metric("adult_present", "yes" if status.adult_present else "no")
    c3.metric("alone for (s)", f"{status.isolation_elapsed_seconds:.1f}")
    tier_txt = {0: "ok", 1: "ALERT", 2: "ESCALATED"}[status.tier]
    c4.metric("tier", tier_txt)

    if status.tier >= 2:
        st.error(f"🚨 Baby alone {status.isolation_elapsed_seconds:.0f}s — past escalation ({tier2_s:.0f}s)")
    elif status.tier == 1:
        st.warning(f"⚠️ Baby alone {status.isolation_elapsed_seconds:.0f}s — past alert threshold ({tier1_s:.0f}s)")
    elif status.alone:
        st.info(f"Baby alone {status.isolation_elapsed_seconds:.0f}s — below alert threshold ({tier1_s:.0f}s)")
    else:
        st.success("Baby not alone (no baby in frame, or an adult is present)")


def _timeline(statuses: list[BabyAloneStatus], tier1_s: float, tier2_s: float) -> None:
    df = pd.DataFrame(
        {
            "time_s": [round(s.timestamp, 2) for s in statuses],
            "alone_seconds": [s.isolation_elapsed_seconds for s in statuses],
            "alone": [s.alone for s in statuses],
        }
    )
    base = alt.Chart(df)
    area = base.mark_area(opacity=0.5, color="#5eead4").encode(
        x=alt.X("time_s:Q", title="clip time (s)"),
        y=alt.Y("alone_seconds:Q", title="continuous seconds alone"),
    )
    t1 = alt.Chart(pd.DataFrame({"y": [tier1_s]})).mark_rule(color="#ffb020", strokeDash=[6, 3]).encode(y="y:Q")
    t2 = alt.Chart(pd.DataFrame({"y": [tier2_s]})).mark_rule(color="#ff5d5d", strokeDash=[6, 3]).encode(y="y:Q")
    st.altair_chart((area + t1 + t2).properties(height=240), use_container_width=True)


def _render_banner(alerts: list[BabyAloneAlert]) -> None:
    if not alerts:
        return
    st.subheader("🔔 Baby-alone notifications")
    for a in alerts:
        (st.error if a.tier >= 2 else st.warning)(
            f"[{a.timestamp:.0f}s] {a.message}  ·  source: {a.source_label}"
        )


# ---------------------------------------------------------------------------
# Upload (dev) mode
# ---------------------------------------------------------------------------

def _render_upload(
    uploaded, tier1_s: float, tier2_s: float, conf: float, skip: int,
    model_path: str | None, imgsz: int = 640,
) -> None:
    path = _tmp_path(uploaded)
    total, fps = _probe(path)
    if total <= 0:
        st.error("Could not read this video file.")
        return

    # Include the weights file's mtime, not just its path: promoting a new
    # checkpoint overwrites models/baby_detector.pt in place, so a path-only
    # key would keep serving detections from the previous model.
    model_stamp = ""
    if model_path and Path(model_path).exists():
        model_stamp = str(int(Path(model_path).stat().st_mtime))
    cache_key = f"_presence_{path}_{conf}_{skip}_{int(fps)}_{model_path}_{imgsz}_{model_stamp}"
    if cache_key not in st.session_state:
        detector = PersonBabyDetector(model_path, confidence_threshold=conf, device="cpu", imgsz=imgsz)
        with st.spinner(f"Detecting people/babies (every {skip} frame(s)) — one-time pass..."):
            st.session_state[cache_key] = run_presence(
                source=str(path), detector=detector, fps=int(fps), skip=skip
            )
    presence = st.session_state[cache_key]

    # Cheap replay under current thresholds. Banner-only in dev (no external sends
    # while scrubbing); the AlertDispatcher path is exercised in live mode.
    collected: list[BabyAloneAlert] = []
    notifier = BabyAloneNotifier(banner_sink=collected.append)
    statuses = evaluate_isolation(presence, tier1_s, tier2_s, notifier=notifier, source_label=uploaded.name)

    st.caption(f"**{uploaded.name}** · {total} frames @ {fps:.0f} fps · detection sampled every {skip} frame(s)")
    _render_banner(collected)

    st.divider()
    st.subheader("Annotated playback")
    # Rendered once per (video, model, thresholds) and cached. Re-encoding on
    # every threshold tweak would make the slider unusable.
    video_key = f"{cache_key}_video_{int(tier1_s)}_{int(tier2_s)}"
    if video_key not in st.session_state:
        out = Path(tempfile.gettempdir()) / f"annotated_{abs(hash(video_key))}.mp4"
        with st.spinner("Rendering annotated video..."):
            st.session_state[video_key] = _annotated_video(path, statuses, fps, skip, out)
    rendered = st.session_state[video_key]
    if rendered is None:
        st.info("Could not render the annotated video — use the frame inspector below.")
    else:
        # Cap the display width instead of letting Streamlit stretch to the
        # container. Portrait clips (one of ours is 356x640) would otherwise be
        # upscaled ~4x, which just magnifies compression artifacts and makes the
        # detections harder to judge, not easier.
        probe = cv2.VideoCapture(str(rendered))
        native_w = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        native_h = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
        probe.release()
        portrait = native_h > native_w
        display_w = min(native_w, 420 if portrait else 860)
        st.video(str(rendered), width=display_w)
        st.caption(
            f"{native_w}x{native_h} · plays at {fps / max(skip, 1):.1f} fps — the rate "
            "detection actually ran at, so the clip runs in real time rather than "
            "implying frames we never analysed."
        )

    st.divider()
    st.subheader("Frame inspector")
    idx = st.slider("Frame", 0, len(statuses) - 1, 0)
    status = statuses[idx]

    col_img, col_meta = st.columns([3, 2])
    with col_img:
        bgr = _frame_at(path, status.frame_index)
        if bgr is None:
            st.warning("Could not decode this frame.")
        else:
            st.image(cv2.cvtColor(_draw_boxes(bgr, status), cv2.COLOR_BGR2RGB), use_container_width=True)
    with col_meta:
        _status_line(status, tier1_s, tier2_s)

    st.divider()
    st.subheader("Isolation timeline")
    _timeline(statuses, tier1_s, tier2_s)


# ---------------------------------------------------------------------------
# Live (prod-shaped) mode
# ---------------------------------------------------------------------------

def _render_live(url: str, max_seconds: int, tier1_s: float, tier2_s: float,
                 conf: float, skip: int, send_alerts: bool, model_path: str | None,
                 imgsz: int = 640) -> None:
    st.caption(f"Live source: `{url}` · running up to {max_seconds}s")

    if not st.button("Start live monitoring", type="primary"):
        st.info("Press **Start live monitoring** to open the feed and run the baby-alone loop.")
        return

    banner_area = st.container()
    collected: list[BabyAloneAlert] = []

    dispatcher = None
    if send_alerts:
        dispatcher = AlertDispatcher(
            telegram_token=os.environ.get("TELEGRAM_BOT_TOKEN"),
            telegram_chat_id=os.environ.get("TELEGRAM_CHAT_ID"),
            webhook_url=os.environ.get("WEBHOOK_URL"),
            webhook_secret=os.environ.get("WEBHOOK_SECRET"),
        )
    notifier = BabyAloneNotifier(banner_sink=collected.append, alert_dispatcher=dispatcher)

    detector = PersonBabyDetector(model_path, confidence_threshold=conf, device="cpu", imgsz=imgsz)
    status_ph = st.empty()
    fired: list[BabyAloneAlert] = []

    start = time.time()
    try:
        for status in stream_baby_alone(
            source=url, detector=detector, tier1_seconds=tier1_s, tier2_seconds=tier2_s,
            notifier=notifier, fps=15, skip=skip, source_label=url,
        ):
            if time.time() - start > max_seconds:
                break
            with status_ph.container():
                _status_line(status, tier1_s, tier2_s)
            if collected:
                fired.extend(collected)
                collected.clear()
                with banner_area:
                    _render_banner(fired)
    except RuntimeError as exc:
        st.error(f"Could not open live source `{url}`: {exc}")
        return

    st.success("Live run finished (reached time limit or stream ended).")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Baby-Alone Workbench", page_icon="👶", layout="wide")
    st.title("👶 Baby-Alone Detector — Dev Workbench")
    st.caption("Stage 1 anchor feature: is a baby alone (no adult) for longer than a configurable duration?")

    cfg = _default_config()

    st.sidebar.header("Source")
    mode = st.sidebar.radio("Mode", ["Upload video (dev)", "Live feed (prod)"])

    st.sidebar.header("Alone-duration thresholds")
    tier1_s = st.sidebar.slider(
        "Alert if alone for (seconds)", 1.0, 900.0,
        float(cfg.isolation_tier1_minutes) * 60.0, 1.0,
    )
    tier2_s = st.sidebar.slider(
        "Escalate if alone for (seconds)", tier1_s + 1.0, 1800.0,
        max(float(cfg.isolation_tier2_minutes) * 60.0, tier1_s + 1.0), 1.0,
    )

    st.sidebar.header("Detection")
    conf = st.sidebar.slider("Detection confidence", 0.1, 0.9, 0.5, 0.05)
    skip = st.sidebar.slider("Detect every Nth frame", 1, 15, 5, 1)

    st.sidebar.header("Model")
    choices = registry.available()
    if not choices:
        st.sidebar.error("No trained checkpoints found — falling back to the size heuristic.")
        model_path, imgsz = None, 640
    else:
        default = registry.default()
        chosen = st.sidebar.selectbox(
            "Detector", choices,
            index=choices.index(default) if default in choices else 0,
            format_func=lambda c: c.label,
        )
        model_path, imgsz = str(chosen.path), chosen.imgsz
        st.sidebar.caption(chosen.note)
        # imgsz is not cosmetic: it comes from the run's own args.yaml, and a
        # 960-trained model run at 640 loses most of its small-object recall
        # with nothing to indicate anything went wrong.
        st.sidebar.caption(f"Inference at **{imgsz}px** (matches how it was trained).")

    if mode.startswith("Upload"):
        uploaded = st.sidebar.file_uploader("Video file", type=["mp4", "mov", "avi", "mkv"])
        if uploaded is None:
            st.info("⬅️ Upload a clip to inspect the baby-alone detector frame by frame.")
            return
        _render_upload(uploaded, tier1_s, tier2_s, conf, skip, model_path, imgsz)
    else:
        url = st.sidebar.text_input("RTSP URL or webcam index", value="0")
        max_seconds = st.sidebar.slider("Max run time (seconds)", 5, 120, 20, 5)
        send_alerts = st.sidebar.checkbox("Also send prod alerts (Telegram/webhook)", value=False)
        if send_alerts:
            st.sidebar.caption("Requires real TELEGRAM_*/WEBHOOK_URL in .env; no-ops if unset.")
        _render_live(url, max_seconds, tier1_s, tier2_s, conf, skip, send_alerts, model_path, imgsz)


main()
