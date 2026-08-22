# Training on a rented GPU (vast.ai)

Why this over Colab: the box is yours until you destroy it. No idle reclaim, no
12-hour ceiling, and `tmux` means a closed laptop is irrelevant. For this
workload it also costs well under a pound.

Local MPS runs `yolo11s @ 960` at **343 s/epoch**. A 3090-class card should be
roughly **15–30 s/epoch** — verify against your own first few epochs rather than
trusting that estimate, but the order of magnitude is the point: a 19-hour local
run becomes one to two hours.

---

## 1. Pick an instance

Sort by **$/hr**, then filter:

| requirement | why |
|---|---|
| **≥12 GB VRAM** | `yolo11s @ 960, batch 8` needs far less, but headroom costs nothing at these prices. A 3090/4090 (24 GB) is ideal |
| **reliability > 99%** | a host that drops mid-run wastes more than it saves |
| **upload speed > 100 Mbps** | you are pushing 174 MB and pulling weights back |
| **PyTorch template image** | saves installing CUDA + torch yourself |

Choose a **PyTorch** template when creating the instance. Disk: 30 GB is plenty
(174 MB data + weights + checkpoints).

Avoid the very cheapest listings — they are usually cheap because of poor
reliability or bandwidth, and a failed run costs more than the saving.

## 2. Copy the data across

vast.ai gives you an SSH line like `ssh -p 12345 root@ssh5.vast.ai`. Use the
same host and port for `scp`:

```bash
scp -P 12345 ~/Desktop/child_adult_v6_colab.zip root@ssh5.vast.ai:/workspace/
scp -P 12345 deploy/vast_setup.sh deploy/vast_train.sh root@ssh5.vast.ai:/workspace/
```

If the connection is flaky, `rsync` resumes instead of restarting — which is
exactly what went wrong on the Colab attempt, where a partial upload produced a
`BadZipFile`:

```bash
rsync -avP -e "ssh -p 12345" ~/Desktop/child_adult_v6_colab.zip root@ssh5.vast.ai:/workspace/
```

## 3. Set up and verify

```bash
ssh -p 12345 root@ssh5.vast.ai
cd /workspace && bash vast_setup.sh
```

This checks the GPU, tests the archive, **verifies the dataset fingerprint against
the manifest**, patches `data.yaml`, and installs Ultralytics. It stops on any
mismatch rather than training on the wrong data — the whole point of comparing
two architectures is that nothing else differs.

## 4. Train

```bash
bash vast_train.sh
```

Runs `yolo11s` then `yolo11n` back to back inside tmux, using the hyperparameters
recorded in the manifest so they cannot drift from the local run.

```
detach       Ctrl-b then d          (safe to close the laptop)
reattach     tmux attach -t train
follow log   tail -f /workspace/train.log
```

## 5. Pull the results back, then destroy the instance

**Copy the weights off before destroying anything.** The disk goes with the
instance.

```bash
rsync -avP -e "ssh -p 12345" root@ssh5.vast.ai:/workspace/runs/ ./model_training/runs/
```

Then **destroy** the instance in the vast.ai console — not just "stop". A stopped
instance still bills for storage.

Locally:

```bash
./.venv/bin/python -m model_training.evaluate --run child_adult_v6_s
./.venv/bin/python -m model_training.evaluate --run child_adult_v6_n
```

Both models, same test split, same code path — a real comparison.

## Cost

Rough: a 3090 at typical marketplace rates, two runs of 400 epochs each, is
**one to three hours of GPU time**. Prices move constantly, so read the current
listing rather than this paragraph — but this workload is small, and the bill
should be a rounding error compared to the time saved.

The expensive mistake is leaving an instance running after the job finishes.
Destroy it as soon as the weights are copied.

---

## Making runs faster

Measured baseline: `yolo11n @960 batch 8` ran at **19.2 s/epoch** on a 3090 —
145 ms per batch, of which only ~40 ms is the model. The rest was waiting for
data.

**1. Workers (the big one, and free).** The local config pins `workers: 2`
because macOS and MPS stall above that. That value was being shipped to Linux
boxes with 10–80 cores. With `mosaic=1.0` every sample assembles four images, so
batch 8 decodes and augments ~32 images per step — with two workers. Now set
from `os.cpu_count()` on the host. Expect the largest single improvement here.

**2. `cache="ram"` (also free).** ~1,200 images at this resolution fit easily in
the 32 GB+ these boxes carry. Removes repeated JPEG decode from epoch two on.

Neither changes results — they only change how fast data reaches the GPU — so
both are safe to vary between runs that must stay comparable.

**3. Run the freeze settings in parallel.** `yolo11n` at batch 8 uses a few GB
of a 24 GB card, so two runs fit on one GPU. They contend for CPU dataloading,
so with workers now tuned this is worth less than it looks — but on a 2-GPU
instance, one run per GPU is close to free wall-time halving.

**4. Do NOT raise `batch` to "use the GPU properly".** Batch size changes
gradient noise and therefore the result. Raising it means the sweep can no
longer be compared against `child_adult_v6_n`, and you would have to re-run that
baseline too — spending the saving and then some.

**What is not worth optimising:** `imgsz`. Dropping 960 → 640 is roughly 2.25x
less compute and costs the entire small-object capability (recall in the
0.00–0.10 band goes from 15.4% to zero). Measured, not assumed.

### One GPU or two?

For a 2-run sweep, a 2x instance is **cheaper in total and half the wall time** —
which is counterintuitive, because the hourly rate is higher:

| instance | $/hr | GPUs | CPU | workers/run | wall | total |
|---|---|---|---|---|---|---|
| 1x 3090 | 0.130 | 1 | 9 | 7 | 2.0 h | **$0.260** |
| 2x 3090 | 0.223 | 2 | 20 | 8 | 1.0 h | **$0.223** |

1.7x the rate doing 2x the work in parallel comes out ahead. The 2x box also
carries more CPU (20 vs 9), which matters now that dataloading is the bottleneck
— even split across two concurrent jobs it gives more workers per run than the
1x box does for a single one.

`vast_sweep.sh` detects the GPU count and assigns one run per card with
`CUDA_VISIBLE_DEVICES`. Each process sees a single GPU and addresses it as
device 0, so nothing else changes.

This only holds while runs ≥ GPUs. A 2x box running a single job wastes half of
what you are paying for.
