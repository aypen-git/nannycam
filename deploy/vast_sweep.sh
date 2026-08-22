#!/usr/bin/env bash
# Freeze sweep: how much of COCO's backbone should we keep?
#
# Fine-tuning every layer on 1,060 narrow images specialised the backbone. The
# result beats COCO on our own test split (86.4% vs 85.1% localisation recall)
# and agrees with it only 37% of the time on footage it has never seen. Freezing
# the backbone is the standard mitigation; this measures how much to freeze
# rather than guessing.
#
#   11  the whole backbone (modules 0-10, 52% of params)
#   23  everything except the Detect head - maximum retention, least adaptation
#
# freeze=0 is deliberately NOT in the default set: child_adult_v6_n already is
# that run, trained on a rented CUDA GPU (device 0, /workspace/...) against a
# dataset with the identical fingerprint. Repeating it would cost two hours to
# reproduce a number we hold. Pass it explicitly if you want it anyway:
#
#   bash vast_sweep.sh 0 11 23
#
# All runs use yolo11n - the n-vs-s question is settled: equal accuracy, 27%
# faster, a third the parameters.
#
#   bash vast_sweep.sh
#
# Detach with Ctrl-b d; reattach with tmux attach -t sweep

set -euo pipefail

DATA="${DATA:-/workspace/child_adult_v6}"
OUT="${OUT:-/workspace/runs}"
FREEZES=("${@:-11 23}")
read -r -a FREEZES <<< "${FREEZES[*]}"

[ -f "$DATA/data.yaml" ] || { echo "No dataset at $DATA - run vast_setup.sh first"; exit 1; }
grep -q PLACEHOLDER "$DATA/data.yaml" && { echo "data.yaml not patched - re-run vast_setup.sh"; exit 1; }

cat > /workspace/_sweep.py <<'PY'
"""One freeze setting, otherwise identical to the local run.

Hyperparameters come from MANIFEST.json rather than being restated, so the only
variable across the sweep is how much of the backbone is held fixed.
"""
import json, os, sys
from ultralytics import YOLO

data_dir, out_dir, freeze = sys.argv[1], sys.argv[2], int(sys.argv[3])
manifest = json.load(open(f"{data_dir}/MANIFEST.json"))

args = dict(manifest["hyperparameters"])

# Host-tunable settings, deliberately NOT shipped in the manifest: they change
# throughput, never results, so they belong to the machine rather than the
# experiment. The manifest's own "host_tunable" key documents this.
#
# workers: mosaic=1.0 assembles four images per sample, so batch 8 decodes and
# augments ~32 images per step. The local config pins this to 2 because macOS
# stalls above that; on a multi-core Linux box that setting alone accounted for
# roughly 100 ms of every 145 ms step.
#
# cache="ram": ~1200 images at this resolution fit comfortably, and caching
# removes repeated JPEG decode entirely from epoch two onwards.
workers = min(16, max(2, (os.cpu_count() or 4) - 2))
args.update(
    data=f"{data_dir}/data.yaml",
    device=0,
    project=out_dir,
    name=f"child_adult_v7_n_freeze{freeze}",
    workers=workers,
    cache="ram",
)
if freeze:
    args["freeze"] = freeze

print(f"\n{'=' * 60}\nfreeze={freeze}\n{'=' * 60}")
for k in sorted(args):
    print(f"  {k:16} {args[k]}")

model = YOLO("yolo11n.pt")
model.train(**args)

metrics = model.val(data=f"{data_dir}/data.yaml", split="test", device=0)
print(f"\nTEST freeze={freeze}")
print(f"  mAP50     {float(metrics.box.map50):.4f}")
print(f"  mAP50-95  {float(metrics.box.map):.4f}")
for i, name in enumerate(manifest["classes"]):
    print(f"  {name:6} AP50 {float(metrics.box.ap50[i]):.4f}")
PY

# One run per GPU, in parallel, when the box has more than one. A 2x instance
# is ~1.7x the hourly rate but finishes in half the wall time, so it is cheaper
# in total as well as faster - but only if both cards are actually used, which
# means CUDA_VISIBLE_DEVICES per process rather than device=0 for everything.
#
# Each process sees exactly one GPU and addresses it as device 0, which is why
# _sweep.py can keep using device=0 unchanged.
N_GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')
echo "detected ${N_GPU} GPU(s), ${#FREEZES[@]} run(s) to do"

SCRIPT="set -e; "
if [ "$N_GPU" -gt 1 ] && [ "${#FREEZES[@]}" -gt 1 ]; then
    i=0
    for f in "${FREEZES[@]}"; do
        gpu=$(( i % N_GPU ))
        SCRIPT+="CUDA_VISIBLE_DEVICES=${gpu} python3 /workspace/_sweep.py '$DATA' '$OUT' '$f' "
        SCRIPT+="> /workspace/sweep_freeze${f}.log 2>&1 & "
        i=$(( i + 1 ))
    done
    # Without an explicit wait the shell exits immediately and tmux tears down
    # the whole session, killing every background job with it.
    SCRIPT+="wait; "
    SCRIPT+="cat /workspace/sweep_freeze*.log > /workspace/sweep.log; "
else
    for f in "${FREEZES[@]}"; do
        SCRIPT+="python3 /workspace/_sweep.py '$DATA' '$OUT' '$f' 2>&1 | tee -a /workspace/sweep.log; "
    done
fi
tmux kill-session -t sweep 2>/dev/null || true
tmux new-session -d -s sweep "$SCRIPT"
echo "Sweep started in tmux session 'sweep': freeze = ${FREEZES[*]} across ${N_GPU} GPU(s)"
echo "  attach:  tmux attach -t sweep"
echo "  log:     tail -f /workspace/sweep_freeze*.log   (per-run when parallel)"
echo
echo "IMPORTANT: the winner cannot be chosen from test-split mAP - all three will"
echo "look nearly identical there. Bring the weights home and compare them with:"
echo "  python -m model_training.ood_benchmark --clips <unseen clips>"
