#!/usr/bin/env bash
# Train both architectures on the same split, inside tmux so an SSH drop
# cannot kill the run.
#
# This is the whole reason to rent a box rather than use Colab: the session
# belongs to you until you destroy it, so a closed laptop is irrelevant.
#
#   bash vast_train.sh              # both models, one after the other
#   bash vast_train.sh yolo11n.pt   # just one
#
# Then detach with Ctrl-b d, and reattach later with:  tmux attach -t train

set -euo pipefail

DATA="${DATA:-/workspace/child_adult_v6}"
OUT="${OUT:-/workspace/runs}"
MODELS=("${@:-yolo11s.pt yolo11n.pt}")
read -r -a MODELS <<< "${MODELS[*]}"

[ -f "$DATA/data.yaml" ] || { echo "No dataset at $DATA - run vast_setup.sh first"; exit 1; }
grep -q "PLACEHOLDER" "$DATA/data.yaml" && { echo "data.yaml path not patched - re-run vast_setup.sh"; exit 1; }

cat > /workspace/_run.py <<'PY'
"""Train one model with exactly the hyperparameters the local run used.

Reading them from MANIFEST.json rather than restating them is the point: the
comparison between architectures is only meaningful if nothing else differs,
and hand-copied hyperparameters drift.
"""
import json, sys
from ultralytics import YOLO

data_dir, out_dir, base = sys.argv[1], sys.argv[2], sys.argv[3]
manifest = json.load(open(f"{data_dir}/MANIFEST.json"))

args = dict(manifest["hyperparameters"])
suffix = base.replace("yolo11", "").replace(".pt", "")
args.update(
    data=f"{data_dir}/data.yaml",
    device=0,
    project=out_dir,
    name=f"child_adult_v6_{suffix}",
    # Batch stays as exported. A bigger GPU tempts you to raise it, but batch
    # size changes gradient noise and therefore the result - raise it and you
    # are comparing training setups, not architectures.
)
print(f"\n=== {base} ===")
for k in sorted(args):
    print(f"  {k:16} {args[k]}")

model = YOLO(base)
model.train(**args)

metrics = model.val(data=f"{data_dir}/data.yaml", split="test", device=0)
print(f"\nTEST  {base}")
print(f"  mAP50     {float(metrics.box.map50):.4f}")
print(f"  mAP50-95  {float(metrics.box.map):.4f}")
for i, name in enumerate(manifest["classes"]):
    print(f"  {name:6} AP50 {float(metrics.box.ap50[i]):.4f}")
PY

SCRIPT="set -e; "
for m in "${MODELS[@]}"; do
  SCRIPT+="python3 /workspace/_run.py '$DATA' '$OUT' '$m' 2>&1 | tee -a /workspace/train.log; "
done
SCRIPT+="echo; echo ALL RUNS COMPLETE; echo 'Copy weights off the box BEFORE destroying the instance.'; exec bash"

tmux kill-session -t train 2>/dev/null || true
tmux new-session -d -s train "$SCRIPT"
echo "Training started in tmux session 'train'."
echo "  attach:  tmux attach -t train"
echo "  detach:  Ctrl-b then d"
echo "  log:     tail -f /workspace/train.log"
echo "  results: $OUT"
