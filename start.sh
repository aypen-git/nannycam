#!/usr/bin/env bash
# Install on first use, then run. Safe to run again at any time.
#
#   ./start.sh demo            look around, no camera needed
#   ./start.sh                 watch the camera set in .env
#   ./start.sh --source 0      watch a webcam
#   ./start.sh check           test the camera, model, sound and alerts
#   ./start.sh analyze FILE    check a recording
set -euo pipefail
cd "$(dirname "$0")"

say() { printf '%s\n' "$*"; }

python=""
for candidate in python3.12 python3.13 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1 &&
     "$candidate" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 13))' 2>/dev/null; then
    python="$candidate"; break
  fi
done
if [ ! -x .venv/bin/python ] && [ -z "$python" ]; then
  say "Nannycam needs Python 3.10 to 3.13. Get it from https://www.python.org/downloads/"
  exit 2
fi

# Model files are stored with Git LFS. Without it, clones hold tiny placeholders.
if head -c 40 models/v7f11_yolo11n_960.pt 2>/dev/null | grep -q 'git-lfs'; then
  if git lfs version >/dev/null 2>&1; then
    say "Downloading the trained models"; git lfs pull
  else
    say "The trained models are missing. Install Git LFS (https://git-lfs.com), then run this again."
    exit 2
  fi
fi

stamp=.venv/.installed
if [ ! -f "$stamp" ] || [ pyproject.toml -nt "$stamp" ]; then
  say "Installing (a few minutes the first time)"
  [ -x .venv/bin/python ] || "$python" -m venv .venv
  if [ "$(uname -s)" = Linux ] && ! command -v nvidia-smi >/dev/null 2>&1; then
    # Without this, Linux downloads several GB of GPU libraries it cannot use.
    .venv/bin/python -m pip install --quiet torch torchvision \
      --index-url https://download.pytorch.org/whl/cpu
  fi
  .venv/bin/python -m pip install --quiet --editable .
  .venv/bin/python -m nannycam fetch-models ||
    say "The crying model could not be downloaded. Everything else works without it."
  touch "$stamp"
fi

if [ ! -f .env ]; then
  cp .env.example .env
  chmod 600 .env
  say "Created .env for your camera and alert settings"
fi

case "${1:-run}" in
  demo|check|analyze|test-alert|fetch-models) exec .venv/bin/python -m nannycam "$@" ;;
  run) if [ $# -gt 0 ]; then shift; fi ;;
esac

# Monitoring restarts if it crashes. Stopping it (0) or a setup mistake (2) ends it.
child=0
trap 'if [ "$child" -ne 0 ]; then kill -TERM "$child" 2>/dev/null || true; fi' INT TERM
wait_for=5
while true; do
  began=$(date +%s)
  .venv/bin/python -m nannycam run "$@" &
  child=$!
  code=0
  wait "$child" || code=$?
  # A signal interrupts wait before the child has finished saying goodbye.
  while kill -0 "$child" 2>/dev/null; do code=0; wait "$child" || code=$?; done
  case $code in 0|2|130|143) exit "$code" ;; esac
  if [ $(( $(date +%s) - began )) -gt 300 ]; then wait_for=5; fi
  say "Nannycam stopped unexpectedly (code $code). Restarting in ${wait_for}s"
  sleep "$wait_for"
  wait_for=$(( wait_for < 60 ? wait_for * 2 : 60 ))
done
