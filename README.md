# Nannycam

Edge-AI baby monitoring pipeline — modular Python packages for video capture, detection, pose estimation, presence/isolation logic, cry classification, impact heuristics, event scoring, alerts, and a review dashboard.

Built following the [Week 0–7 dev plan](Dev_Plan_Weeks_0-7_Cloud_GPU.md).

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

cp .env.example .env   # edit thresholds and credentials

python scripts/verify_imports.py
```

## Baby-alone detector + workbench

The Stage-1 anchor feature: detect when a baby is alone in the room (present,
no adult) continuously for longer than a **configurable duration**, and fire a
notification. The detection logic is source-agnostic — the same code runs on an
uploaded file (dev) or a live RTSP / webcam feed (prod).

Core modules:

* `nannycam/baby_alone.py` — `run_presence` (detection pass) + `evaluate_isolation`
  (cheap threshold replay) for the dev workbench, and `stream_baby_alone` (live
  generator) for a real-time feed. Both share `BabyAloneDetector`.
* `nannycam/notify.py` — `BabyAloneNotifier` fans alerts to a Streamlit banner
  now, and to `AlertDispatcher` (Telegram / webhook) when its credentials are
  set (dormant otherwise).

### Streamlit workbench

```bash
streamlit run inspector.py
```

* **Upload mode (dev)** — drop in a clip, scrub frames, watch `baby_present` /
  `adult_present` / the isolation timer, and see the alert banner. Detection is
  cached so moving the duration sliders re-evaluates instantly.
* **Live mode (prod)** — point it at an RTSP URL or webcam index; it runs the
  same detection code as a real-time loop and fires the notifier live.

> Baby-vs-adult is a Stage-1 size heuristic on pretrained YOLO — good enough to
> tune the isolation logic, replaced by the Stage-2.1 fine-tune. It flickers on
> real footage, which can reset the "continuously alone" timer; that's expected
> at this stage.

### Docker

```bash
docker compose up --build
```

Open http://localhost:8501. The image bakes in the pretrained YOLO weights
and `test-fixtures/` clips, so it needs no network access or host repo at
runtime. `.env` (if present) is passed through for threshold defaults; the
UI falls back to built-in defaults if it's missing.

## Project layout

```
nannycam/
├── capture/          FrameGrabber       — file / RTSP / webcam ingestion + ring buffer
├── detect/           PersonBabyDetector — YOLO person/baby boxes
├── pose/             PoseEstimator      — keypoints per detection
├── tracker/          Tracker            — persistent IDs (IoU matching)
├── presence/         IsolationMonitor   — baby-alone tier timers
├── baby_alone.py     BabyAloneDetector  — source-agnostic baby-alone detection
├── notify.py         BabyAloneNotifier  — banner now, Telegram/webhook later
├── audio/            CryClassifier      — cry/no-cry windows
│                     CryAccumulator     — unattended-crying episodes
├── impact/           ImpactGate         — proximity → velocity → recoil
├── scorer/           EventScorer        — fuse events → Tier 0–3
├── alerts/           AlertDispatcher    — Telegram + webhook
├── dashboard/        MonitoringDashboard — Flask alert review UI
└── types.py          Shared dataclasses (Frame, Detection, PipelineEvent, …)
```

Each package exposes **one primary class** (plus small helper types where needed). Import from the package root:

```python
from nannycam.capture import FrameGrabber
from nannycam.detect import PersonBabyDetector
from nannycam.pose import PoseEstimator
from nannycam.presence import IsolationMonitor
from nannycam.audio import CryClassifier, CryAccumulator
from nannycam.impact import ImpactGate
from nannycam.scorer import EventScorer
from nannycam.alerts import AlertDispatcher
from nannycam.dashboard import MonitoringDashboard
```

## How the modules connect

```mermaid
flowchart LR
    subgraph ingest
        CAP[FrameGrabber]
        AUD[CryClassifier]
    end

    subgraph vision
        DET[PersonBabyDetector]
        POS[PoseEstimator]
    end

    subgraph logic
        PRE[IsolationMonitor]
        CRY[CryAccumulator]
        IMP[ImpactGate]
    end

    SC[EventScorer]
    AL[AlertDispatcher]
    DB[MonitoringDashboard]

    CAP -->|Frame| DET
    DET -->|Detection| POS
    DET -->|baby/adult booleans| PRE
    POS -->|pose history| IMP

    AUD -->|CrySample| CRY
    PRE -->|IsolationEvent| SC
    CRY -->|UnattendedCryingEvent| SC
    IMP -->|ImpactGateResult| SC

    SC -->|PipelineEvent tier ≥ 1| AL
    SC -->|PipelineEvent| DB
    CAP -->|dump_clip on alert| DB
```

### Per-frame video path

1. **`FrameGrabber`** reads BGR frames from an RTSP URL or local MP4 and maintains a seconds-sized ring buffer for clip export.
2. **`PersonBabyDetector`** runs YOLO on each frame → bounding boxes tagged `baby`, `adult`, or `person`.
3. **`PoseEstimator`** crops each box and returns skeleton keypoints (used by impact logic and debug overlays).
4. Derive **`PresenceFrame`** booleans (`baby_present`, `adult_present`) from tracked detections and feed **`IsolationMonitor`**.

### Audio path (parallel)

5. Short microphone windows go to **`CryClassifier`** → **`CryAccumulator`**, which groups cry segments and fires when accumulated duration exceeds the threshold **and** no adult is present.

### Impact path

6. Rolling **`PoseResult`** history per track ID feeds **`ImpactGate`**: wrist-to-baby proximity → keypoint velocity spike → baby recoil within N frames. A separate action-recognition model (Week 6) confirms before tier-2 escalation.

### Scoring & output

7. **`EventScorer`** is pure rule logic — no ML — mapping module events to severity:

   | Tier | Trigger |
   |------|---------|
   | 0 | Weak / partial signal — log only |
   | 1 | Isolation tier 1 **or** unattended crying |
   | 2 | Impact confirmed **or** isolation tier 2 |
   | 3 | Repeated tier-2 within rolling window |

8. Tier ≥ 1 events go to **`AlertDispatcher`** (Telegram photo + message, optional webhook JSON) and **`MonitoringDashboard`** (list, clip playback, false-alarm feedback → SQLite).

### Example wiring (pseudo-pipeline)

```python
import os
from dotenv import load_dotenv

from nannycam.capture import FrameGrabber
from nannycam.detect import PersonBabyDetector
from nannycam.pose import PoseEstimator
from nannycam.presence import IsolationMonitor
from nannycam.audio import CryClassifier, CryAccumulator
from nannycam.impact import ImpactGate
from nannycam.scorer import EventScorer
from nannycam.alerts import AlertDispatcher
from nannycam.dashboard import MonitoringDashboard
from nannycam.types import PresenceFrame

load_dotenv()

grabber = FrameGrabber(os.environ["VIDEO_SOURCE"], buffer_seconds=30, fps=15)
detector = PersonBabyDetector(os.environ["YOLO_MODEL_PATH"])
pose = PoseEstimator()
isolation = IsolationMonitor(
    tier1_minutes=float(os.environ["ISOLATION_TIER1_MINUTES"]),
    tier2_minutes=float(os.environ["ISOLATION_TIER2_MINUTES"]),
)
cry_acc = CryAccumulator(
    gap_seconds=float(os.environ["CRY_GAP_SECONDS"]),
    threshold_seconds=float(os.environ["CRY_ACCUMULATION_THRESHOLD_SECONDS"]),
)
impact = ImpactGate(
    proximity_radius_px=float(os.environ["IMPACT_PROXIMITY_RADIUS_PX"]),
    velocity_threshold=float(os.environ["IMPACT_VELOCITY_THRESHOLD"]),
    recoil_window_frames=int(os.environ["IMPACT_RECOIL_WINDOW_FRAMES"]),
)
scorer = EventScorer()
alerts = AlertDispatcher(
    telegram_token=os.environ.get("TELEGRAM_BOT_TOKEN"),
    telegram_chat_id=os.environ.get("TELEGRAM_CHAT_ID"),
    webhook_url=os.environ.get("WEBHOOK_URL"),
)
dashboard = MonitoringDashboard(
    db_path=os.environ["DATABASE_PATH"],
    clips_dir=os.environ["CLIPS_DIR"],
)

pose_histories: dict[int, list] = {}

with grabber:
    for frame in grabber:
        dets = detector.detect(frame)
        poses = pose.estimate(frame, dets)

        baby_present = any(d.class_name == "baby" for d in dets)
        adult_present = any(d.class_name in ("adult", "person") for d in dets)

        pf = PresenceFrame(frame.timestamp, baby_present, adult_present)
        for iso in isolation.update(pf):
            for ev in scorer.ingest_isolation(iso):
                dashboard.register(ev)
                alerts.dispatch(ev)

        for p in poses:
            pose_histories.setdefault(p.track_id, []).append(p)
            pose_histories[p.track_id] = pose_histories[p.track_id][-60:]

        if poses:
            result = impact.check(pose_histories.get(poses[0].track_id, []))
            for ev in scorer.ingest_impact(result, frame.timestamp):
                if ev.tier.value >= 1:
                    clip = grabber.dump_clip(10, 5, f"data/clips/{ev.event_id}.mp4")
                    ev.clip_path = str(clip)
                dashboard.register(ev)
                alerts.dispatch(ev)
```

## Configuration

All tunable thresholds live in `.env` (see `.env.example`). A central `config.py` with validation is the next Week 0 step in the dev plan.

## Development roadmap

| Week | Module focus |
|------|----------------|
| 1 | `capture` — ring buffer, clip dump, tests |
| 2 | `detect` — YOLO fine-tune for baby class |
| 3 | `pose` + ByteTrack IDs |
| 4 | `presence` — isolation timers |
| 5 | `audio` — cry classifier + accumulator |
| 6 | `impact` — rule chain + action confirmation |
| 7 | `scorer`, `alerts`, `dashboard`, Docker |

## License

Private / unlicensed — not for redistribution.
