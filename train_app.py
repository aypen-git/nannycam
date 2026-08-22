"""Streamlit workbench for growing the training set and retraining from it.

Upload an image and its YOLO label file, check the boxes render where you
expect, add it to the dataset, and kick off a retrain - without touching a
shell.

Two things worth knowing about how this behaves:

* **Training always uses the whole merged dataset**, not just what you upload.
  Fine-tuning on a handful of images alone would overwrite what the model
  learned from the other ~900 (catastrophic forgetting), so an upload is added
  to the pool and everything is retrained together.
* **Class ids are normalised on upload.** Every dataset we've taken in so far
  used a different convention, and one shipped a data.yaml that contradicted
  its own labels. You pick the convention, the preview shows you the resolved
  names, and what gets written to disk is always baby=0 / adult=1.

Run: ``streamlit run train_app.py --server.port 8502``
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

from model_training import config  # noqa: E402
from model_training.label_io import (  # noqa: E402
    format_label,
    parse_label,
    render_boxes,
    safe_stem,
    to_our_convention,
)

# Derived from config rather than hardcoded: this app WRITES the source that
# resplit READS, so a second copy of the path is a way for the two to drift
# apart silently - uploads landing somewhere training never looks.
UPLOAD_ROOT = next(s["root"] for s in config.SOURCES if s["name"] == "user_uploads")
UPLOAD_IMAGES = UPLOAD_ROOT / "images"
UPLOAD_LABELS = UPLOAD_ROOT / "labels"
TRAIN_LOG = _ROOT / "model_training" / "runs" / "train_app.log"

VENV_PYTHON = _ROOT / ".venv" / "bin" / "python"

# ---------------------------------------------------------------------------
# Dataset / training helpers
# ---------------------------------------------------------------------------


def uploaded_pairs() -> list[tuple[Path, Path]]:
    pairs = []
    for image in sorted(UPLOAD_IMAGES.glob("*")):
        if image.suffix.lower() not in config.IMAGE_EXTENSIONS:
            continue
        label = UPLOAD_LABELS / f"{image.stem}.txt"
        if label.exists():
            pairs.append((image, label))
    return pairs


def count_source_images(source: dict) -> int:
    root = source["root"]
    total = 0
    dirs = [root / "images"] if source.get("flat_layout") else [root / s / "images" for s in config.SPLITS]
    for d in dirs:
        if d.is_dir():
            total += sum(1 for p in d.iterdir()
                         if p.suffix.lower() in config.IMAGE_EXTENSIONS and not p.name.startswith("."))
    return total


def training_running() -> bool:
    proc = st.session_state.get("train_proc")
    return proc is not None and proc.poll() is None


def start_training(smoke: bool) -> None:
    """Rebuild the derived dataset, then train - as one detached subprocess.

    Rebuild must happen first: an upload is not in the training set until
    resplit.py has folded it into the derived dataset.
    """
    TRAIN_LOG.parent.mkdir(parents=True, exist_ok=True)
    train_cmd = f"{VENV_PYTHON} -m model_training.train" + (" --smoke" if smoke else "")
    script = (
        f"cd {_ROOT} && "
        f"{VENV_PYTHON} -m model_training.data_prep.resplit && "
        f"{train_cmd}"
    )
    log = open(TRAIN_LOG, "w")
    st.session_state["train_proc"] = subprocess.Popen(
        ["/bin/sh", "-c", script], stdout=log, stderr=subprocess.STDOUT
    )
    st.session_state["train_started"] = time.time()
    st.session_state["train_smoke"] = smoke


def run_dir_for(smoke: bool) -> Path:
    name = config.SMOKE_OVERRIDES["name"] if smoke else config.HYPERPARAMETERS["name"]
    return config.RUNS_ROOT / name


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Training data workbench", page_icon=":material/model_training:", layout="wide")
st.title(":material/model_training: Training data workbench")
st.caption("Add labelled examples to the dataset and retrain the baby/adult detector.")

UPLOAD_IMAGES.mkdir(parents=True, exist_ok=True)
UPLOAD_LABELS.mkdir(parents=True, exist_ok=True)

tab_upload, tab_dataset, tab_train = st.tabs(["Upload example", "Dataset", "Train"])

# --- Upload -----------------------------------------------------------------

with tab_upload:
    left, right = st.columns([2, 3])

    with left:
        st.subheader("1. Choose files")
        image_file = st.file_uploader("Image", type=["jpg", "jpeg", "png", "bmp", "webp"])
        label_file = st.file_uploader("YOLO label (.txt)", type=["txt"])

        st.subheader("2. Which class id is the adult?")
        convention = st.radio(
            "Label convention in your file",
            ["0 = adult, 1 = baby", "0 = baby, 1 = adult"],
            help=(
                "Every dataset added so far used 0 = adult. Check the preview before "
                "saving - one source's own data.yaml contradicted its actual labels."
            ),
            label_visibility="collapsed",
        )
        source_is_adult_zero = convention.startswith("0 = adult")

    with right:
        st.subheader("3. Check the preview")
        if image_file is None or label_file is None:
            st.info("Upload both an image and its label file to see the boxes.")
        else:
            data = np.frombuffer(image_file.getvalue(), np.uint8)
            image_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image_bgr is None:
                st.error("Could not decode that image.")
            else:
                raw_boxes, errors = parse_label(label_file.getvalue().decode("utf-8", "replace"))
                for err in errors:
                    st.error(err)
                if raw_boxes:
                    boxes = to_our_convention(raw_boxes, source_is_adult_zero)
                    st.image(
                        cv2.cvtColor(render_boxes(image_bgr, boxes), cv2.COLOR_BGR2RGB),
                        width="stretch",
                    )
                    counts = {name: 0 for name in config.CLASS_NAMES}
                    for cls, *_ in boxes:
                        counts[config.CLASS_NAMES[cls]] += 1
                    st.write(" · ".join(f"**{k}**: {v}" for k, v in counts.items()))
                    st.caption(
                        "Green = baby, magenta = adult. If those look swapped, flip the "
                        "convention on the left before saving."
                    )

                    stem = safe_stem(image_file.name)
                    target_image = UPLOAD_IMAGES / f"{stem}{Path(image_file.name).suffix.lower()}"
                    exists = target_image.exists()
                    if exists:
                        st.warning(f"`{target_image.name}` already exists and will be overwritten.")

                    if st.button(":material/add: Add to dataset", type="primary"):
                        target_image.write_bytes(image_file.getvalue())
                        (UPLOAD_LABELS / f"{stem}.txt").write_text(format_label(boxes))
                        st.success(f"Saved as `{stem}` (normalised to baby=0 / adult=1).")

# --- Dataset ----------------------------------------------------------------

with tab_dataset:
    st.subheader("Sources feeding the next training run")
    rows = []
    for source in config.SOURCES:
        rows.append({
            "source": source["name"],
            "images": count_source_images(source),
            "path": str(source["root"]),
        })
    st.dataframe(rows, width="stretch", hide_index=True)
    st.caption(f"Total: **{sum(r['images'] for r in rows)}** images across {len(rows)} sources.")

    st.divider()
    st.subheader("Your uploads")
    pairs = uploaded_pairs()
    if not pairs:
        st.info("Nothing uploaded yet.")
    else:
        st.write(f"{len(pairs)} uploaded example(s).")
        for image_path, label_path in pairs[-12:]:
            with st.container(border=True):
                cols = st.columns([1, 2])
                bgr = cv2.imread(str(image_path))
                if bgr is not None:
                    boxes, _ = parse_label(label_path.read_text())
                    cols[0].image(cv2.cvtColor(render_boxes(bgr, boxes), cv2.COLOR_BGR2RGB), width="stretch")
                cols[1].write(f"**{image_path.name}**")
                cols[1].code(label_path.read_text().strip() or "(empty)", language=None)

# --- Train ------------------------------------------------------------------

with tab_train:
    st.subheader("Retrain the detector")
    st.info(
        "Training runs on the **whole merged dataset**, not only your uploads. "
        "Fine-tuning on a few images alone would overwrite what the model learned "
        "from the rest (catastrophic forgetting), so everything is retrained together "
        "from the COCO base model.",
        icon=":material/info:",
    )

    smoke = st.toggle(
        "Quick run (30 epochs)",
        value=True,
        help="Quick run proves the pipeline in a few minutes. Turn off for the full "
             "300-epoch ceiling with early stopping - better results, much slower.",
    )

    running = training_running()
    if st.button(
        ":material/play_arrow: Rebuild dataset and train",
        type="primary",
        disabled=running,
    ):
        start_training(smoke)
        st.rerun()

    if running:
        elapsed = int(time.time() - st.session_state.get("train_started", time.time()))
        st.warning(f"Training in progress — {elapsed // 60}m {elapsed % 60}s elapsed.", icon=":material/hourglass:")

        run_dir = run_dir_for(st.session_state.get("train_smoke", True))
        results = run_dir / "results.csv"
        if results.exists():
            import pandas as pd
            frame = pd.read_csv(results)
            frame.columns = [c.strip() for c in frame.columns]
            keep = [c for c in ["epoch", "train/box_loss", "val/box_loss",
                                "metrics/mAP50(B)", "metrics/mAP50-95(B)"] if c in frame.columns]
            st.dataframe(frame[keep].tail(10), width="stretch", hide_index=True)
        else:
            st.caption("Waiting for the first epoch to finish...")

        if st.button(":material/stop: Stop after this epoch"):
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / config.FLAG_STOP).touch()
            st.success("Stop requested — training will save and exit at the end of this epoch.")

        st.button(":material/refresh: Refresh")

    proc = st.session_state.get("train_proc")
    if proc is not None and proc.poll() is not None:
        code = proc.returncode
        if code == 0:
            st.success("Training finished.", icon=":material/check_circle:")
            run_dir = run_dir_for(st.session_state.get("train_smoke", True))
            weights = run_dir / "weights" / "best.pt"
            if weights.exists():
                st.write(f"New weights: `{weights}`")
                st.caption(
                    "Not live yet. Evaluate before promoting — a run can score well on the "
                    "stock-photo test split and still do poorly on real footage."
                )
                if st.button(":material/publish: Promote to production model"):
                    live = _ROOT / "models" / "baby_detector.pt"
                    backup = _ROOT / "models" / f"baby_detector_backup_{int(time.time())}.pt"
                    if live.exists():
                        backup.write_bytes(live.read_bytes())
                    live.write_bytes(weights.read_bytes())
                    st.success(f"Promoted. Previous model backed up to `{backup.name}`.")
        else:
            st.error(f"Training failed (exit code {code}). Last lines of the log:")

    if TRAIN_LOG.exists():
        with st.expander("Training log"):
            st.code("".join(TRAIN_LOG.read_text(errors="replace").splitlines(keepends=True)[-40:]) or "(empty)",
                    language=None)
