# Nannycam: datasets and baseline test

31 December 2026. Repo read at `fdf501b` (another session was editing it; nothing in `nannycam/` was changed by this work). No training was done.

## Verdict

**The detector is not ready to be launched as a product parents can rely on.** It works as a demo in daylight, with the child large in the frame.

With the app's default model (`v7f11`) at the app's confidence of 0.35, judged one frame at a time:

| What matters | Result |
|---|---|
| "Child alone" frames it gets wrong (would not count as alone) | **35%**: 14% child not seen, 21% an adult that is not there |
| "Adult with child" frames wrongly read as "child alone" | **15%** (17 of 113) |
| Empty rooms with a false "child" | **3.5%** (12 of 343) |
| Children found when under 20% of frame height (synthetic test) | **34%** |
| Children under about 4 correctly found in simulated night images | **4%** |
| Speed on this Mac | fine: 6 ms per frame on GPU, 33 ms on CPU |

These are single-frame numbers. The app combines many frames over time before alerting, which should remove some one-off errors. Errors that repeat on a still scene will not average out. **Real alert rates could not be measured, because there is no test video.**

## 1. What was tested

- **Images:** 1,501 from the Open Images V7 test and validation splits. His listed training sources are Roboflow exports, his own videos and his own shoot, so these are very likely unseen. I could not check this, because his data is not in the repo.
- **Hand-reviewed set:** 240 baby-tagged images (217 kept). I, an AI, judged by eye whether each child was about 4 or under, or older. One reviewer, not verified. It holds 213 young-child boxes but only 48 adults, so its adult numbers are rough.
- **Unreviewed set:** the other images with people (mostly adult-and-child photos). "Child" means any Boy or Girl label, at any age. It has 656 adults.
- **Empty rooms:** 343 bedrooms, living rooms and cots. Five more were labelled person-free but had a person in them, so I removed them.
- **Night:** simulated (grey, darkened, noise added). **This is not real infrared.**
- **Small subjects:** each reviewed photo shrunk to 50%, 30% and 15% and pasted onto an empty room. This isolates size, but is not a real camera view.
- A detection counts if its box overlaps the true box by at least half (IoU 0.5).
- The weights were run directly with Ultralytics, not through the app's pipeline.

## 2. Results (confidence 0.35)

All models and also confidence 0.5 are in [results/tables.md](results/tables.md). "COCO fallback" is stock YOLOv8n plus the app's rule "shorter than 35% of the frame is a child".

### Child and adult

| Model | Young-child recall | Young-child precision | Adult recall (reviewed / other set) | Adult precision (reviewed / other set) |
|---|---|---|---|---|
| **v7f11 (default)** | 66% | 80% | 65% / 33% | 30% / 38% |
| v7f23 | 67% | 75% | 31% / 18% | 22% / 33% |
| v6n | 54% | 82% | 58% / 30% | 30% / 39% |
| v6s | 48% | 81% | 60% / 29% | 28% / 38% |
| v5 | 72% | 82% | 38% / 19% | 45% / 48% |
| v1 | 74% | 88% | 52% / 17% | 50% / 54% |
| COCO fallback | 3% | 43% | 85% / 54% | 16% / 33% |

- **Babies get called adults.** This is why adult precision is so low. I looked at 30 of `v7f11`'s 70 false adult boxes on the reviewed set: all but a few were on a child, mostly a young one. It often puts a "child" and an "adult" box on the same baby.
- **The COCO fallback must never be what ships.** It calls any large person an adult, so it misses 95% of "child alone" frames.
- **No model wins everywhere.** `v1` does better on close-up children and worse on adults and small subjects. Do not swap the default on the strength of one column.

### "Child alone", per frame

380 frames with a child and no adult; 113 with both.

| Model | Missed: child not seen | Missed: phantom adult | False "alone" with adult present | Empty room: false child |
|---|---|---|---|---|
| **v7f11** | 14% | 21% | 15% | 3.5% |
| v7f23 | 18% | 21% | 43% | 2.9% |
| v6n | 22% | 10% | 11% | 7.9% |
| v6s | 27% | 11% | 12% | 7.0% |
| v5 | 7% | 7% | 45% | 5.5% |
| v1 | 7% | 7% | 35% | 13.1% |
| COCO fallback | 95% | 3% | 0% | 1.7% |

### By size: was a box found at all (either class)

Real and shrunk frames together. Height is the person's share of frame height.

| Children | under 0.20 (n=366) | 0.20 to 0.35 (n=244) | 0.35 to 0.55 (n=177) | over 0.55 (n=193) |
|---|---|---|---|---|
| **v7f11** | 34% | 77% | 84% | 88% |
| v6n | 31% | 67% | 78% | 77% |
| v5 | 2% | 33% | 67% | 85% |
| COCO fallback | 23% | 73% | 87% | 93% |
| stock yolo11s at 960 | 73% | 90% | 94% | 79% |

| Adults | under 0.20 (n=58) | 0.20 to 0.35 (n=47) | 0.35 to 0.55 (n=42) | over 0.55 (n=45) |
|---|---|---|---|---|
| **v7f11** | 38% | 70% | 81% | 73% |
| stock yolo11s at 960 | 72% | 94% | 98% | 82% |

Stock `yolo11s` finds small people about twice as often as his models. It cannot tell child from adult, but it shows the gap can be closed.

### Simulated night

| Model | Young-child recall | Adult recall |
|---|---|---|
| **v7f11** | 4% | 58% |
| v7f23 | 32% | 56% |
| v6n | 0% | 0% |
| v1 | 46% | 27% |

Treat the exact figures with caution. A follow-up check without the noise showed `v6n` still finding something in 74% of dark grey images, so **added noise does most of the damage** to it. `v7f11` still finds people in dim images but tends to call children adults. Real infrared footage is needed to settle this.

### Speed (1280x720 frame, Apple M5 Pro, median)

| Model | GPU (MPS) | CPU |
|---|---|---|
| v7f11, v7f23, v6n (960) | 6 to 8 ms | 33 to 40 ms |
| v6s (960) | 20 ms | 66 ms |
| v5, v2, v1 (640) | 5 ms | 19 ms |

Speed is not a problem on this Mac. Cheaper home hardware was not tested.

### One quick fix tried, no training

Keeping only the surer of two heavily overlapping boxes (IoU over 0.6) cut `v7f11` phantom adults from 21% to 5%. But "child not seen" rose from 14% to 21%, and false "alone" rose from 15% to 20%. Total missed frames fell from 35% to 26%. It is a trade-off, not a free fix, and it was tried on the same images it was measured on.

## 3. Datasets

"Checked" means I read the licence or terms at the source or in the downloaded files. "Search only" means a web search reported it and someone should confirm it.

### Downloaded (about 1 GB; see [data/MANIFEST.md](data/MANIFEST.md))

| Dataset | Size taken | Licence | Commercial use | Tests | Limits |
|---|---|---|---|---|---|
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) | 1,501 images, 413 MB, plus 285 MB of labels | Images CC BY 2.0, labels CC BY 4.0 (image licence checked in the CSV) | Yes, with credit. Google does not warrant each image's licence | child/adult, size, indoor, empty rooms | No age labels. Mostly close family photos, not ceiling cameras. Some missing boxes |
| [ESC-10](https://github.com/karolpiczak/ESC-50) (part of ESC-50) | 400 clips, 40 crying baby, 176 MB | CC BY (search only) | Yes, with credit | cry vs other sounds | Very small; few household sounds |
| [donateacry](https://github.com/gveres/donateacry-corpus) | 457 cleaned cries, 130 MB with archive | ODbL (stated in its README) | Yes, but a shared database must stay ODbL | cry recall | Cries only; unchecked phone uploads |

### Usable without an account, not downloaded

| Dataset | Licence | Commercial use | Notes |
|---|---|---|---|
| [Open Images train split](https://storage.googleapis.com/openimages/web/download_v7.html) | as above | Yes | Best free source for more training images and empty rooms |
| [COCO](https://cocodataset.org) | labels CC BY 4.0; images under Flickr terms (search only) | Unclear per image | No child/adult labels; stock YOLO already learned from it |
| [ESC-50 full](https://github.com/karolpiczak/ESC-50) | CC BY-NC (search only) | **No** | |

### Needs you (account, agreement or a request)

I did not create accounts or accept any terms.

| Dataset | What you would do | Licence (search only) | Commercial use | Value and limits |
|---|---|---|---|---|
| Roboflow [Child Adult Detection](https://universe.roboflow.com/worktest-qs9lv/child-adult-detection) (about 6.8k), [Children vs Adults](https://universe.roboflow.com/children-vs-adults/children-vs-adults-yolo) | Make a Roboflow account, export | CC BY 4.0 as listed by uploaders | Yes if the uploader had the rights | Easy training data. May overlap what he used. Check class order by eye |
| [SyRIP](https://coe.northeastern.edu/Research/AClab/SyRIP/) and other [ACLab infant sets](https://ostadabbas.sites.northeastern.edu/datasets) | Accept their terms (downloading counts as agreeing) | Non-commercial | **No** | Infant poses, lying and sitting |
| SmallSleeps (overnight cot video) | Email the authors | not stated | Unknown | The closest thing to real night cot video |
| [BabyView](https://arxiv.org/abs/2406.10447) | Apply for research access | research consent | Unlikely | Filmed from the infant's head, wrong viewpoint |
| [LLVIP](https://github.com/bupt-ai-cz/LLVIP) | Accept terms | non-commercial | **No** | Outdoor adult infrared |
| Distech-IR | Ask the authors | not found | Unknown | Low-resolution indoor thermal, a different sensor |
| [CrowdHuman](https://arxiv.org/abs/1805.00123) | Accept terms | not confirmed (I believe non-commercial) | Assume no | Small people, no child label |
| [CryCeleb](https://arxiv.org/abs/2305.00969) | Hugging Face account | sources disagree; one says non-commercial | Assume no | Many real infant cries |
| Commercial cry sets (Axon Labs, Nexdata on Hugging Face) | Buy a licence | paid | Yes | Vendor claims only |

**Found nothing usable for:** nursery camera video with a clear licence, or infrared footage of small children. Nothing was taken from YouTube or social media.

## 4. Is training needed before 7 January?

**Yes, if the launch promises that it will tell a parent when a baby is alone.** The confidence threshold and simple box merging do not close the gaps at night, at small size, or between baby and adult.

**Six days is enough to train but probably not to prove it works.** His logs show a small model training in about 2 hours. The slow part is collecting and labelling real camera footage.

Options:

1. **Recommended:** launch as an early beta. Say plainly it is not a safety device, works in daylight with the camera close to the child, and do not promise night alerts.
2. Train for 2 to 3 days first. Better numbers are likely, but real-world proof will still be thin.
3. Move the launch date.

### What a training pipeline needs

1. **His data.** `config.py` points to `~/Documents/nannycam-data`, which is not in the repo. Ask for it, especially `shoot_2026_08` (deployment-scale and real infrared) and the holdout. Without it a new model starts from a weaker base.
2. **More training images:** Open Images train split (use the Baby and Toddler tags, and Infant bed and Bedroom for negatives). Keep the images in `research/data/` for testing only.
3. **His own footage, with parents' consent:** several rooms, camera up high, day and real infrared, child small, adult partly in view, empty rooms.
4. **One clear age rule** for "child", applied by a person. Fix babies that carry both labels.
5. **Changes to training:** greyscale, darkening and noise augmentation; keep strong scale-down; try a larger input or `yolo11s`.
6. **A held-out video set** with adult-present times marked, never trained on. `scripts/eval_isolation.py` already measures runs of errors.
7. **Pass marks set before training,** for example missed alerts and false alerts per 24 hours, plus the tables above.
8. **Compute:** this Mac (Apple M5 Pro, 48 GB) is enough for nano and small models.

## 5. Other things found

- **Licence risk, settle before a commercial launch.** Ultralytics YOLO, including models trained with it, is [AGPL-3.0](https://www.ultralytics.com/licensing) by default. A closed or paid product needs their Enterprise licence, or the code must be opened. The repo says "Private / unlicensed". This is from their public pages, not legal advice.
- **`.env.example` points to `models/baby_detector.pt`, which does not exist.** At `fdf501b` the command-line app now stops with an error if `.env` copies that line. Removing the line lets it pick `v7f11`.
- **Crying detection does not exist yet.** There is no cry model in `models/`; the classifier is a stub that answers "not crying".

## 6. What could not be tested

- Alerts over time: no suitable video, so no false or missed alerts per hour.
- Real night-vision or infrared.
- Real nanny-cam viewpoint (high, wide, fixed camera).
- Cry detection (no model).
- Pose, impact detection, notifications, live camera, other hardware.
- Whether any test image is also in his training data.
- Exact ages. The "about 4 or under" split is my own judgement.

## 7. Reproduce

Run from `research/`. `predict.py` skips models that already have a `results/preds_*.json`.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.lock
```

```bash
mkdir -p data/openimages_meta models_stock && (cd data/openimages_meta && B=https://storage.googleapis.com/openimages && for u in v7/oidv7-class-descriptions.csv v5/test-annotations-bbox.csv v5/validation-annotations-bbox.csv v7/oidv7-test-annotations-human-imagelabels.csv v7/oidv7-val-annotations-human-imagelabels.csv 2018_04/test/test-images-with-rotation.csv 2018_04/validation/validation-images-with-rotation.csv; do curl -sSfLO $B/$u; done)
```

```bash
(cd models_stock && for m in yolov8n yolo11n yolo11s; do curl -sSfLO https://github.com/ultralytics/assets/releases/download/v8.3.0/$m.pt; done)
```

```bash
python3.12 -I scripts/select_openimages.py data/openimages_meta data/openimages && python3.12 -I scripts/download_data.py data
```

```bash
.venv/bin/python -I scripts/predict.py "$PWD" "$PWD/../nannycam/models"
```

```bash
.venv/bin/python -I scripts/postprocess.py "$PWD" && .venv/bin/python -I scripts/score.py "$PWD" > results/tables.md
```

```bash
.venv/bin/python -I scripts/speed.py "$PWD" "$PWD/../nannycam/models"
```

```bash
.venv/bin/python -I scripts/checks.py "$PWD" "$PWD/../nannycam/models" results/adult_false_positives.jpg
```

The hand review is in `annotations/` (`contact_sheets.py` draws the numbered sheets it refers to). The donateacry archive was fetched from `https://codeload.github.com/gveres/donateacry-corpus/tar.gz/refs/heads/master`; no script uses it yet.

## Summary

- Gathered 1,501 licensed test images and two small cry-sound sets.
- The default model misses or mislabels about a third of "child alone" frames, confuses babies with adults, and is weak when people are small or the picture is dark.
- It is fast enough.
- Training is needed for a reliable launch; a clearly labelled beta is the realistic 7 January option.
- Real video, real infrared and crying are untested.
- Sort out the YOLO licence before charging money.
