# model_training — baby/adult detector

Produces the fine-tuned checkpoint that `nannycam.detect.PersonBabyDetector`
loads. Nothing here ships: the runtime imports no code from this package, only
the weights file it produces.

**No data lives in this repo.** All datasets are under
`~/Documents/nannycam-data` — see its README for what each source is and how to
add more.

## Run order

```bash
./.venv/bin/python -m model_training.data_prep.resplit          # build the dataset
./.venv/bin/python -m model_training.gates.gate1_class_balance  # enough of each class?
./.venv/bin/python -m model_training.gates.gate2_visual_audit   # are the labels right?
./.venv/bin/python -m model_training.train --smoke              # 30 epochs
./.venv/bin/python -m model_training.evaluate --run baby_adult_v5_smoke
```

Drop `--smoke` for the full run (300-epoch ceiling, `patience=30` decides when
to stop). Run names come from `config.HYPERPARAMETERS["name"]` /
`SMOKE_OVERRIDES["name"]`.

## What resplit.py does

Merges every source in `config.SOURCES` into one training dataset:

1. **Verifies sources are readable** — opens actual image bytes, not just
   directory listings. macOS once revoked read access to a source while listing
   still worked; resplit only symlinks images, so it cheerfully reported "908
   images, leak-free" while 1302 of 1319 were unreadable.
2. **Groups near-duplicates** — Roboflow augmented copies by source image,
   video frames by source video.
3. **Assigns whole groups** to train/valid/test (70/15/15, seed 1337). Never
   individual files: the original export split files at random, leaving 86% of
   `valid` as augmented twins of `train` images.
4. **Normalises class ids** through each source's `class_remap`, so everything
   downstream can assume `baby=0, adult=1`. Images become symlinks, labels are
   written fresh.
5. **Writes `data.yaml`** (what `train.py` reads) and `split_manifest.json`.

Idempotent — deletes and rebuilds `derived/` each run.

## Watching a run

```bash
./.venv/bin/python -m model_training.watch --run baby_adult_v5
```

Reads `results.csv`, which Ultralytics appends once per epoch, so it attaches to
a run already in progress and costs the trainer nothing. Flags rising validation
loss as a possible overfit while the run is still going.

TensorBoard is not installed by default and is off in Ultralytics settings:

```bash
./.venv/bin/pip install tensorboard
./.venv/bin/yolo settings tensorboard=True     # takes effect on the NEXT run
tensorboard --logdir model_training/runs
```

## Mid-run kill switch

From another shell, against the active run directory:

```bash
touch model_training/runs/<run>/LOGGING_OFF   # mute TensorBoard
rm    model_training/runs/<run>/LOGGING_OFF   # resume
touch model_training/runs/<run>/STOP          # finish epoch, save, exit
```

`results.csv` is never muted — it is the permanent record and the source of the
over/underfitting diagnosis.

Logging is not where RAM goes. The TensorBoard *UI* is a separate process you
can start and kill freely, and per-epoch metric writes cost kilobytes. Under
memory pressure the real levers are `batch`, `workers`, `imgsz`, and `mosaic`.

## Source datasets are read-only

`config.assert_writable()` raises if any output path resolves inside a
configured source. Sources are the only copies of their ground truth; the
derived dataset is disposable and rebuilt from them.

## Adding a new dataset

Put it under `nannycam-data/` (`raw/datasets/` if downloaded,
`annotated/` if you labelled it), add one entry to `config.SOURCES`, rerun
`resplit`. **Verify the class order visually first** — `gate2_visual_audit.py`
renders the boxes. Three of four sources so far disagreed with their own stated
class order, and getting it backwards trains a fully inverted model with no
error anywhere.

## Known state

The current model detects reliably on footage resembling its training data
(subjects filling 55–91% of frame height) and poorly on real nanny-cam footage
(subjects at 8–16%). That 5–10× scale gap is measured, not suspected, and is the
open problem — see the design spec for the full analysis.
