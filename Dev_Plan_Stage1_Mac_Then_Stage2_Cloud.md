# Dev Plan: Stage 1 (Mac Only) → Stage 2 (Cloud GPU, Only When Needed)

**How this is organized, and why it changed:** the old week-by-week version mixed "things you can build on your Mac right now" with "things that need a GPU" inside the same week, which made it hard to see what actually gates what. This version splits strictly by *dependency*, not calendar time: Stage 1 is everything that runs on pretrained models or pure logic — zero GPU, zero training, start today. Stage 2 is the three specific training jobs, each one only triggered when Stage 1 actually exposes the gap that training is meant to fill. Your GPU pod is already set up, so when we hit a Stage 2 step, we just use it — no more ceremony needed there.

Every step below has three parts: **What** (the concrete task), **Why** (the underlying reasoning — read this even if you're going to have Claude Code do the typing, since it's what lets you tell if the output is actually right), and **Prompt** (what to hand Claude Code).

---

## STAGE 1 — Mac Only, No Cloud, No Training

**Overall goal:** the full pipeline — capture, detection, pose, tracking, presence/isolation, audio capture, and the impact/shake *geometry* — running end to end on your M1 Pro, tested against your own staged sample clips. Nothing in this stage trains a model. Everything here either uses a pretrained model as-is, or is plain rule-based logic and math.

### Step 1.1 — Environment setup

**What:** Python 3.11 venv; install PyTorch with the MPS backend, OpenCV built with FFMPEG support, Ultralytics (YOLOv8/v11), Docker Desktop.

**Why:** MPS lets your M1's own GPU accelerate *running* pretrained models (detection, pose) without any cloud involvement — Stage 1 never trains anything, so the M1's GPU is plenty. Doing this cleanly once now avoids fighting dependency conflicts later when you're trying to debug actual pipeline logic instead.

**Prompt:**
```
Write setup instructions and a requirements.txt for a Python 3.11 project on
macOS (Apple Silicon) that uses PyTorch with the MPS backend, OpenCV built
with FFMPEG support, and the ultralytics package. Include a quick
verification script that confirms MPS is available and prints True/False.
```

### Step 1.2 — Repo scaffolding and central config

**What:** Module skeleton (`capture`, `detect`, `pose`, `tracker`, `presence`, `audio`, `impact`, `scorer`, `alert`, `dashboard`), and a single `config.py` holding every tunable threshold.

**Why:** You're going to be hand-tuning a lot of numbers by trial and error against your own footage (isolation minutes, impact velocity cutoffs) — if those live scattered across files, tuning becomes archaeology. One config file means "change the threshold, rerun, see what happens" stays a 30-second loop.

**Prompt:**
```
Scaffold a Python project with these modules as separate packages: capture,
detect, pose, tracker, presence, audio, impact, scorer, alerts, dashboard.
Each module should expose one clear class with a documented interface.
Create a central config.py that loads these thresholds from environment
variables with sensible defaults: isolation_tier1_minutes,
isolation_tier2_minutes, cry_gap_seconds, cry_accumulation_threshold_seconds,
impact_proximity_radius_px, impact_velocity_threshold,
impact_recoil_window_frames. Validate ranges on startup and fail loudly on
misconfiguration. Include a README explaining how the modules connect.
```

### Step 1.3 — Stage your test clips

**What:** Put your 1–2 staged sample clips into a `test-fixtures/` folder — and stage 2–3 more of yourself doing *normal* caregiving motions (patting to burp, adjusting a swaddle, picking the baby up) as a contrast set.

**Why:** This is the most important non-coding step in the whole stage. A geometry gate built on proximity + velocity can look correct on paper and still fire on both a slap *and* an enthusiastic burp-pat, because both are "a hand moving fast near a baby." Without contrasting normal-motion clips sitting right next to your violence-simulation clips, you won't discover that confusion until much later — possibly not until a real false alarm in someone's home. Get both classes of footage in front of the code from day one.

**No prompt needed** — just file placement, but tell Claude Code the folder layout you used so later steps can reference it correctly.

### Step 1.4 — Capture pipeline: frame grabber + circular buffer

**What:** `capture.py` reads frames from your local sample video files, holds a rolling N-second buffer, and can dump a clip to disk.

**Why:** The buffer exists so that when something eventually triggers an alert, the saved clip includes the seconds *before* the trigger, not just after — otherwise you get a clip that starts one moment too late to show what actually happened. Building and testing this against your real sample footage now (not a placeholder video) means you're validating real timing behavior immediately.

**Prompt:**
```
Implement capture.py with a FrameGrabber class that reads frames from a
local video file path via OpenCV, pushes frames into a fixed-size circular
buffer sized for N seconds at a given FPS, and exposes
dump_clip(seconds_before, seconds_after, output_path) using cv2.VideoWriter.
Add a manual trigger for testing, and unit tests using the sample clips in
test-fixtures/.
```

### Step 1.5 — Detection: pretrained YOLOv8n, no fine-tuning

**What:** Integrate off-the-shelf YOLOv8n, run it against your sample clips, verify person bounding boxes.

**Why:** COCO's pretrained "person" class already works out of the box. You don't need a baby-specific class to test the impact-gate geometry in this stage — geometry only needs *a* hand near *a* smaller person-shaped box, and generic "person" detections (even if it mislabels the baby as an adult-sized person) are good enough to validate the geometry logic itself. This is exactly why this step needs zero GPU and zero training: you're using the model as shipped.

**Prompt:**
```
Write run_detection.py: load a pretrained YOLOv8n model via ultralytics, run
it frame-by-frame on a video file from test-fixtures/ or the FrameGrabber
from capture.py, draw bounding boxes for the "person" class, print running
FPS to the console.
```

### Step 1.6 — Pose estimation

**What:** Integrate a pretrained pose model (MoveNet Lightning, or YOLO-pose as a fallback) on the detected boxes.

**Why:** Wrist, head, and torso keypoints are the actual inputs your geometry gates will compute on in Step 1.9. MoveNet ships pretrained on general human pose data — it needs no fine-tuning here, because "where is this person's wrist" doesn't depend on your specific baby/nanny scenario the way "is this specifically a baby" does.

**Prompt:**
```
Add pose.py with a PoseEstimator class wrapping MoveNet Lightning (fallback
to ultralytics YOLO-pose if MoveNet setup is painful on macOS), which takes a
cropped person bounding box and returns keypoints with confidence scores.
Add a visualize_skeleton(frame, keypoints) helper so you can eyeball
correctness on your sample clips.
```

### Step 1.7 — Tracking

**What:** ByteTrack integration for persistent IDs across frames.

**Why:** ByteTrack isn't a trained model — it's a Kalman-filter-based prediction-and-matching algorithm, pure math on top of your detections. It's what lets later logic reason about "this specific adult's hand, over the last two seconds" instead of a pile of disconnected per-frame boxes.

**Prompt:**
```
Integrate ByteTrack: add tracker.py that takes per-frame YOLO detections and
returns tracked objects with persistent IDs across frames. Wire it into the
detect -> pose flow so each tracked ID accumulates a short rolling history
of its own pose keypoints, exposed as tracked_object.pose_history.
```

### Step 1.8 — Presence / isolation logic

**What:** `IsolationMonitor` — Tier 1 / Tier 2 timers on `baby_present` / `adult_present` booleans.

**Why:** Zero machine learning in this step at all — it's a timer and a state machine. It's also your single most reliable, highest-value feature, which is exactly why it's worth having fully working and battle-tested before you touch anything that needs training.

**Prompt:**
```
Implement presence.py with an IsolationMonitor class that takes per-frame
baby_present/adult_present booleans with timestamps, tracks continuous
isolation duration, and emits Tier1Event/Tier2Event when configured
thresholds are crossed. Reset correctly when an adult reappears. Also write
simulate_isolation.py: a test harness replaying scripted (timestamp,
baby_present, adult_present) sequences to verify correct firing, including
edge cases like brief adult re-entry and dropped-frame timestamp gaps.
```

### Step 1.9 — Impact/shake geometry gates — tested against your real clips

**What:** Implement the proximity → velocity → recoil rule chain from `impact_rules.py`, then run it against *both* your violence-simulation clip and your normal-caregiving contrast clips from Step 1.3.

**Why — and this is the step your sample videos actually earn their place in:** the real question this whole feature depends on is whether simple geometry (distance + speed + a recoil check) can tell a slap apart from a fast, affectionate pat, using nothing but math on keypoint coordinates. Running the gate chain against synthetic test tuples (as we did earlier) proves the code executes correctly. Running it against your *actual* staged footage is what tells you whether the approach itself works. If it cleanly fires on your violence clip and stays quiet on your caregiving clips, you may not need Stage 2's confirmation model at all for a v1 — a real, cost-saving finding you can only get by testing on real footage, on your own Mac, before spending anything on cloud GPU.

**Prompt:**
```
Implement impact_rules.py with: (1) a proximity check between an adult's
wrist keypoints and the baby's head/torso keypoints within a configurable
radius, (2) a frame-to-frame keypoint velocity calculation, (3) a
recoil/acceleration check on the baby's keypoints in the N frames following
a velocity spike. Compose these into check_impact_gate(pose_history)
returning (bool, confidence). Then write run_impact_test.py that runs this
gate against every clip in test-fixtures/, labeled by filename as either
"violence_sim" or "normal_care", and prints a simple table of which clips
fired the gate and at what confidence — this is your real accuracy check for
this stage.
```

### Step 1.10 — Audio capture only (no classifier yet)

**What:** `audio_capture.py` — short in-memory audio windows from the mic, nothing written to disk.

**Why:** Capture and classification are separable. The classifier itself needs training data and a GPU (Stage 2.2), but the *privacy-preserving capture design* — audio processed in memory, raw waveform never persisted — is independent of that and worth proving out now.

**Prompt:**
```
Write audio_capture.py: a module that records short (e.g. 2-second) audio
windows from the default microphone using sounddevice, and exposes a
callback interface so each window is handed off in memory and never written
to disk.
```

### Step 1.11 — Minimal event scorer + console output

**What:** Wire together whatever's real so far — isolation events and impact-gate geometry results — into a basic console/log output. No dashboard polish yet.

**Why:** Getting an end-to-end path working now, even incomplete, means every later addition (fine-tuned detector, cry classifier, confirmation model) is a drop-in replacement for one slot in an already-working pipeline, not a fresh integration under deadline pressure later.

**Prompt:**
```
Implement a minimal scorer.py that subscribes to events from IsolationMonitor
and the impact gate, and prints a timestamped log line for each: tier level,
source, and confidence. This is a stub for the full EventScorer in Stage 3 —
keep it simple, just prove the wiring works end to end.
```

**Stage 1 deliverable:** A complete pipeline running on your Mac, tested against your own real staged footage, with working isolation alerts and a *measured* answer (from Step 1.9's test table) to "does geometry alone distinguish violence from normal caregiving well enough?" That answer determines how much of Stage 2 you actually need.

---

## STAGE 2 — Cloud GPU, Only the Specific Jobs Stage 1 Justifies

Each of these three is triggered by a specific gap Stage 1 exposed — not by calendar time. Your GPU pod is already provisioned, so each one is just: label/gather data locally → run the training job on the pod → pull weights back → shut the pod down.

### Step 2.1 — Baby-vs-adult detector fine-tune

**Triggered by:** Stage 1 used generic "person" detections, which is fine for testing geometry but not for a real product — presence/isolation logic needs to actually know who's the baby, not just count people in frame.

**Why:** No public dataset reliably distinguishes "baby" as its own class the way you need — you're fine-tuning on your own labeled frames, a few hundred is enough.

**Prompt:**
```
Write a labeling-prep script sampling every Nth frame from your video
library into JPEGs with a manifest CSV for CVAT/Label Studio import. Then
write train_baby_detector.py: fine-tune YOLOv8 to add a "baby" class
alongside "adult"/"person" using a CVAT/Label-Studio-exported YOLO-format
dataset. Print final validation mAP and per-class precision/recall.
```

### Step 2.2 — Cry classifier fine-tune

**Triggered by:** Step 1.10's audio capture works but has no classifier — this is the cheapest, quickest of the three GPU jobs.

**Why:** No general-purpose model reliably tells you "is this specific baby crying" from short clips — you're training a small CNN on public infant-cry corpora plus your own recordings.

**Prompt:**
```
Write train_cry_classifier.py: train a small CNN on log-mel spectrograms for
binary cry/no-cry classification using a train/val split dataset directory.
Log accuracy, precision, recall, F1, and export the final model to ONNX.
```

### Step 2.3 — Action-recognition confirmation model fine-tune

**Triggered by:** *only if* Step 1.9's real-footage test showed the geometry gate firing on your normal-caregiving clips too (false positives). If geometry alone cleanly separated your two clip types, you can defer or entirely skip this step for v1 — it's the most expensive and least certain of the three jobs, so don't build it speculatively.

**Why:** Geometry alone can't distinguish intent, only motion shape — a confirmation model looks at the actual clip content to catch what pure kinematics misses.

**Prompt:**
```
Write prepare_action_dataset.py (extract fixed-length frame sequences from
labeled clips into two classes) and train_action_confirm.py (fine-tune a
lightweight action-recognition model — X3D-XS or MoViNet-A0 — on this small
2-class dataset with heavy augmentation given the tiny dataset size). Export
to ONNX and print a confusion matrix on held-out clips.
```

---

## STAGE 3 — Alerts, Dashboard, Containerization

Once Stage 1's pipeline is complete and Stage 2 has produced whatever fine-tuned weights turned out to be necessary, this stage wires it all together: the full `EventScorer` (Tier 0–3), Telegram notifications, the Flask dashboard with its "false alarm" feedback button, and Docker packaging for both `amd64` (local testing) and `arm64` (for the real hardware bring-up that follows this plan). Ask for this stage's detailed steps once you're actually there — no need to plan it in fine detail before Stage 1 and 2 are done, since what goes into the scorer depends directly on which Stage 2 jobs you ended up needing.
