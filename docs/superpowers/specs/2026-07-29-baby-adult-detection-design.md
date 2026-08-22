# Stage 2.1 — Baby/Adult Detector via Pseudo-Labelled Adults

**Date:** 2026-07-29
**Status:** Approved, in implementation

## Problem

`nannycam.detect.PersonBabyDetector` currently runs in *fallback mode*: pretrained
COCO YOLO detects `person`, and any box shorter than 35% of frame height is
guessed to be the baby. That heuristic is crude and fails whenever an adult is
seated, crouching, or far from the camera.

Stage 2.1 replaces it with a fine-tuned checkpoint that outputs `baby` / `adult`
directly. The blocker is data: the only annotated dataset available today
(`child detection.yolov11`, Roboflow, CC BY 4.0) labels **children only**. No
adult boxes exist.

## Data audit findings (2026-07-29)

Auditing the source export before designing around it surfaced two issues that
materially changed the plan.

### 1. Cross-split leakage (showstopper)

The export's 1985 files are only **649 unique source images**, each duplicated
~3.06× by augmentation. Roboflow split the *augmented files* at random rather
than grouping variants by source image, so augmented siblings straddle splits:

| Overlap | Leaked |
| --- | --- |
| `valid` base images also in `train` | 210 / 245 (86%) |
| `test` base images also in `train` | 189 / 193 (98%) |

Consequence: validation metrics are inflated, and because Ultralytics' early
stopping reads validation fitness, `patience` cannot detect overfitting either.
Any over/underfitting analysis on the stock splits is meaningless.

**Resolution:** re-split by base image ID, assigning every variant of an image to
exactly one split (70/15/15, seeded). Effective size drops to ~454/97/98 unique
images. The original leaky split is discarded, not retained.

### 2. Annotation density is healthy; negatives are absent

An initial `wc -l` count suggesting ~1063 empty label files was a miscount — the
label files carry no trailing newline, so single-box files registered as zero
lines. Corrected figures:

| Split | Files | Empty labels | Child boxes |
| --- | --- | --- | --- |
| train | 1360 | 22 | 1765 |
| valid | 372 | 28 | 462 |
| test | 253 | 0 | 337 |

However, **every one of the 649 unique images contains at least one child**.
The dataset has no background/negative frames, so nothing teaches the model what
an empty room looks like. This is a known gap to close with real data.

### 3. Unlabelled frames (found by Gate 2, after first pseudo-label run)

50 augmented frames carry an empty label file while still plainly showing a
child. They are unusable in both directions: Stage B has no baby box to measure
against, so it labelled the child `adult` (accounting for **12.3% of all adult
boxes**), and leaving them unlabelled would instead teach the model that a child
is background.

**Resolution:** `resplit.py` drops frames whose source label is empty. All 649
unique source images survive, because every dropped frame had an annotated
augmented sibling. Adult boxes fell from 716 to 628 and the class ratio from
0.279 to 0.245, still comfortably above the Gate 1 floor.

## Approach: pseudo-label adults, train one 2-class model

Rejected alternative: a two-model pipeline (stock person detector + baby-only
model, adult = person minus baby). It is already what fallback mode effectively
does, and it costs two forward passes per frame — unattractive for a real-time
monitor. A single 2-class model is one pass and learns adult-specific features.

Accepted cost: adult labels are machine-generated and noisy. The evaluation
design below exists specifically so that noise stays visible rather than
silently inflating metrics.

### Pipeline

```
Stage A  resplit      source (read-only) --group by base id--> derived/ (70/15/15)
Stage B  pseudo-label COCO YOLOv11 person boxes − baby GT (IoU) → adult labels
Stage C  gates        1: class-balance report   2: visual audit render
Stage D  train        YOLOv11n fine-tune, classes [baby, adult]
Stage E  evaluate     per-class metrics, confusion matrix, loss-curve diagnosis
```

### Class ids

`baby` is class **0**, `adult` is class **1**. Keeping `baby` at 0 means the
source labels (single class `0` = child) copy over verbatim with no remapping —
only adult lines are appended. Names match the contract in
`nannycam/detect/detector.py`, which requires `Detection.class_name` to be
exactly `"baby"` or `"adult"`.

### The label-poisoning risk and its mitigation

The subtraction rule assumes every child in every frame is annotated. Where a
child is *not* annotated, its person box matches no baby ground truth and would
be written as `adult` — teaching the model that children are adults, an error
concentrated precisely on the decision boundary we care about.

Mitigation: a person box no taller than `MIN_ADULT_HEIGHT_RATIO` × the tallest
annotated baby in the same frame is dropped rather than labelled adult. It
removed 524 boxes (15% of all person detections). The count is reported so the
filter's impact stays visible.

This filter is deliberately crude and should not outlive the pseudo-labels:

- `1.15` is a chosen constant, not a value derived from the data.
- Being *relative* to babies in the same frame, it mishandles perspective — a
  distant adult can be shorter in frame than a nearby child.
- It cannot apply at all when a frame has no baby annotation, which is how the
  unlabelled-frame problem above went undetected until Gate 2 rendered it.
- How many of the 524 dropped boxes were genuine adults is unmeasured.

A stronger signal is available and unused: body proportion from pose keypoints
(the repo already ships `nannycam/pose/` and `yolov8n-pose.pt`). It was not worth
building for labels with a one-day lifespan, but it is the right answer if
pseudo-labelling ever needs to be more than a stopgap.

## Original data protection

`/Users/ayushpandey/Downloads/child detection.yolov11` is the only copy of the
ground-truth annotations and is treated as strictly read-only.

- Derived dataset lives at `data/derived/baby_adult_v1/` (gitignored).
- Images are **symlinked** per-file — no duplication of image bytes.
- Labels are **real copies**, because they are mutated (adult lines appended)
  and because Ultralytics writes a `.cache` scan file adjacent to the labels
  directory, which must not land in the source folder.
- `config.assert_writable()` raises if any write target resolves inside the
  source tree. Enforcement, not convention.

## Evaluation design

Because adult labels are self-generated, a high adult mAP may only mean the
model reproduced the pseudo-labeller's blind spots. Therefore:

- **Per-class** precision/recall/mAP50/mAP50-95, reported separately.
- **Confusion matrix**, to expose baby↔adult confusion specifically.
- **Loss-curve diagnosis** from `results.csv`: diverging train↓/val↑ indicates
  overfitting; both flat and high indicates underfitting. Now meaningful only
  because the leakage fix makes the validation split genuinely held out.
- **Gate 1 class balance** contextualises the adult numbers. At a severe
  imbalance (worse than ~1:10) the adult AP should be disregarded, not chased.

## Training configuration

`epochs=300` with `patience=30` — 300 is a ceiling; early stopping governs. On
~454 unique training images a full 300 epochs would overfit badly unchecked.

Corrections applied to the originally drafted hyperparameters:

- Removed `blur: 0.05` — not a valid Ultralytics `train()` argument; would raise.
  Blur/noise augmentation is applied internally by Albumentations at fixed
  probability if installed, and is not tunable via `train()`.
- Raised `scale` from `0.1` to `0.3` for better distance/scale generalisation on
  a fixed-position camera with a small dataset.
- Added `patience: 30`.
- `workers` reduced to 2 — macOS + MPS dataloader workers are a common source of
  stalls, and Ultralytics already force-clears memory each epoch on MPS.

## Mid-run kill switch

Requested explicitly. An `on_fit_epoch_end` callback polls two flag files in the
run directory (verified to fire immediately before Ultralytics' `if self.stop:
break`, so a stop lands on the current epoch after the checkpoint is saved):

- `LOGGING_OFF` — mutes the TensorBoard writer. `results.csv` stays on
  regardless: it is the permanent record and the cheap one. Delete to resume.
- `STOP` — sets `trainer.stop`, finishing the epoch, saving, and exiting cleanly.

Note the underlying premise was largely mistaken: per-epoch metric writes cost
kilobytes and microseconds, and the TensorBoard *UI* is already a separate
process that can be started and killed freely. Real RAM levers are `batch`,
`workers`, `imgsz`, and `mosaic`. The switch is built as requested regardless.

## Module layout

```
model_training/            # one parent for everything that exists to produce a model
├── config.py              # single source of truth + write guard
├── callbacks.py           # kill switch
├── data_prep/
│   ├── resplit.py         # Stage A
│   └── pseudo_label.py    # Stage B
├── gates/
│   ├── gate1_class_balance.py
│   └── gate2_visual_audit.py
├── train.py               # Stage D
├── evaluate.py            # Stage E
└── runs/                  # Ultralytics output (gitignored)
```

`inference/` is deliberately absent: the shipped runtime already exists as
`nannycam/detect/detector.py`, and it must not import from `model_training/`.
The deliverable is a weights file that drops into `PersonBabyDetector`.

## Scope for today vs tomorrow

**Today** (child-only data): build the full pipeline, run both gates, and do a
30-epoch smoke run to prove training works end to end. A full 300-epoch run is
deliberately deferred — it would mostly produce a number to be discarded.

**Tomorrow** (real baby+adult annotations): point `config.py` at the new
dataset, rerun `train.py` unchanged, and diff `evaluate.py` output against
today's baseline to quantify what the pseudo-labels cost. Stage B and the gates
become unnecessary at that point and should be retired, not maintained.

## Out of scope

- Hand-verified trusted holdout (~100 images). Deferred: with real annotations
  arriving tomorrow, hand-labelling today buys little. Revisit only if real data
  does not materialise.
- Retraining or modifying `PersonBabyDetector` itself. Stage 2.1 delivers
  weights against its existing interface.
