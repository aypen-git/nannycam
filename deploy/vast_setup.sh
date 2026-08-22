#!/usr/bin/env bash
# Provision a rented GPU instance for a child/adult training run.
#
# Run this ON THE INSTANCE, after the dataset zip has been copied across.
# It verifies the data before installing anything, because a truncated
# transfer is the most likely failure and the cheapest one to catch early -
# training silently on a partial dataset costs GPU-hours and produces a number
# you would then blame on the architecture.
#
#   bash vast_setup.sh /workspace/child_adult_v6_colab.zip

set -euo pipefail

ZIP="${1:-/workspace/child_adult_v6_colab.zip}"
DATA="${2:-/workspace/child_adult_v6}"

echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
  || { echo "No GPU visible - wrong instance or driver problem. Stop here."; exit 1; }

echo
echo "=== data ==="
[ -f "$ZIP" ] || { echo "Not found: $ZIP"; exit 1; }
echo "  archive: $(du -h "$ZIP" | cut -f1)"
# Fail on a truncated transfer before spending anything on setup.
python3 -c "
import zipfile, sys
try:
    z = zipfile.ZipFile('$ZIP')
except zipfile.BadZipFile:
    sys.exit('  ARCHIVE TRUNCATED OR CORRUPT - re-copy it. This is what a partial upload looks like.')
bad = z.testzip()
if bad: sys.exit(f'  corrupt member: {bad}')
print(f'  members: {len(z.namelist())}  integrity: OK')
"

mkdir -p "$DATA"
unzip -q -o "$ZIP" -d "$DATA"

echo
echo "=== verifying the split is identical to the local run ==="
python3 - "$DATA" <<'PY'
import glob, hashlib, json, os, sys
data = sys.argv[1]
manifest = json.load(open(f"{data}/MANIFEST.json"))
digest = hashlib.blake2b(digest_size=16)
counts = {}
for split in ("train", "valid", "test"):
    labels = sorted(glob.glob(f"{data}/{split}/labels/*.txt"))
    counts[split] = len(labels)
    for lp in labels:
        digest.update(os.path.basename(lp).encode())
        digest.update(open(lp, "rb").read())
actual = digest.hexdigest()
print(f"  expected {manifest['fingerprint']} {manifest['counts']}")
print(f"  actual   {actual} {counts}")
if actual != manifest["fingerprint"]:
    sys.exit("  MISMATCH - the dataset differs from the local one. Comparing models "
             "trained on different data measures nothing. Re-copy the archive.")
print("  fingerprint OK")

# A macOS absolute path means nothing here.
yaml_path = f"{data}/data.yaml"
text = open(yaml_path).read().replace("path: PLACEHOLDER", f"path: {data}")
open(yaml_path, "w").write(text)
print(f"\n{text}")
PY

echo "=== python deps ==="
# Record torch BEFORE installing anything. On NVIDIA NGC images torch is a
# vendor build tuned to that container's CUDA, and `pip install ultralytics`
# will happily swap it for a generic PyPI wheel compiled against a different
# CUDA - which usually shows up only as cuda=False much later, with nothing
# in the output explaining why training suddenly runs on CPU.
BEFORE=$(python3 -c "import torch; print(f'{torch.__version__}|{torch.cuda.is_available()}')" 2>/dev/null) \
  || { echo "  torch missing - pick a PyTorch template image"; exit 1; }
echo "  torch before: $BEFORE"

pip install -q "ultralytics>=8.3,<8.5"

AFTER=$(python3 -c "import torch; print(f'{torch.__version__}|{torch.cuda.is_available()}')")
echo "  torch after : $AFTER"
python3 -c "import ultralytics; print(f'  ultralytics {ultralytics.__version__}')"

if [ "$BEFORE" != "$AFTER" ]; then
    echo
    echo "  WARNING: installing ultralytics changed the torch build."
    echo "    was: $BEFORE"
    echo "    now: $AFTER"
    echo "  Common on NGC images. If cuda flipped to False, training will fall back"
    echo "  to CPU and take days. Reinstall the image's own torch, or use the"
    echo "  'PyTorch (Vast)' template instead, where there is nothing to clobber."
fi
case "$AFTER" in
    *"|False") echo "  FATAL: CUDA unavailable to torch - refusing to start a CPU run."; exit 1 ;;
esac

echo
echo "Ready. Start training with:  bash vast_train.sh"
