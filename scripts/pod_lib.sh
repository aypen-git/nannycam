#!/usr/bin/env bash
# Shared helpers for RunPod pod_up / pod_down wrappers.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RUNPOD_CLI="${RUNPOD_CLI:-runpodctl}"
RUNPOD_POD_NAME="${RUNPOD_POD_NAME:-nannycam-train}"
RUNPOD_POD_ID="${RUNPOD_POD_ID:-}"
RUNPOD_HOURLY_RATE_USD="${RUNPOD_HOURLY_RATE_USD:-0.44}"
RUNPOD_STATE_DIR="${RUNPOD_STATE_DIR:-.runpod}"
RUNPOD_SSH_KEY="${RUNPOD_SSH_KEY:-$HOME/.ssh/id_ed25519}"
RUNPOD_SPOT_BID="${RUNPOD_SPOT_BID:-}"
RUNPOD_START_TIMEOUT_SEC="${RUNPOD_START_TIMEOUT_SEC:-300}"

die() {
  echo "error: $*" >&2
  exit 1
}

info() {
  echo "==> $*"
}

load_dotenv() {
  local env_file="${1:-$REPO_ROOT/.env}"
  if [[ -f "$env_file" ]]; then
    # shellcheck disable=SC1090
    set -a
    source "$env_file"
    set +a
  fi
}

require_runpodctl() {
  command -v "$RUNPOD_CLI" >/dev/null 2>&1 \
    || die "$RUNPOD_CLI not found. Install: https://docs.runpod.io/runpodctl/overview"
}

session_file() {
  mkdir -p "$REPO_ROOT/$RUNPOD_STATE_DIR"
  echo "$REPO_ROOT/$RUNPOD_STATE_DIR/${RUNPOD_POD_NAME}.json"
}

resolve_pod_id() {
  if [[ -n "$RUNPOD_POD_ID" ]]; then
    echo "$RUNPOD_POD_ID"
    return
  fi

  local json
  json="$("$RUNPOD_CLI" pod list --name "$RUNPOD_POD_NAME" --all -o json 2>/dev/null || true)"
  [[ -n "$json" ]] || die "failed to list pods — is RUNPOD_API_KEY configured? ($RUNPOD_CLI config --apiKey ...)"

  RUNPOD_POD_ID="$(
    POD_NAME="$RUNPOD_POD_NAME" python3 - <<'PY' "$json"
import json, os, sys
raw = sys.argv[1]
try:
    data = json.loads(raw)
except json.JSONDecodeError as exc:
    raise SystemExit(f"invalid JSON from runpodctl pod list: {exc}")
pods = data if isinstance(data, list) else data.get("pods", data.get("data", []))
name = os.environ["POD_NAME"]
matches = [p for p in pods if p.get("name") == name or p.get("podName") == name]
if not matches:
    raise SystemExit(f"no pod named {name!r}; set RUNPOD_POD_ID or create the pod in RunPod")
if len(matches) > 1:
    ids = [m.get("id") or m.get("podId") for m in matches]
    raise SystemExit(f"multiple pods named {name!r}: {ids}")
pod_id = matches[0].get("id") or matches[0].get("podId")
if not pod_id:
    raise SystemExit("matched pod is missing id field")
print(pod_id)
PY
  )" || die "could not resolve pod id for name '$RUNPOD_POD_NAME'"

  echo "$RUNPOD_POD_ID"
}

pod_status() {
  local pod_id="$1"
  local json
  json="$("$RUNPOD_CLI" pod get "$pod_id" -o json 2>/dev/null || true)"
  [[ -n "$json" ]] || { echo "UNKNOWN"; return; }
  python3 -c '
import json, sys
data = json.loads(sys.argv[1])
pod = data[0] if isinstance(data, list) else data.get("pod", data)
status = (
    pod.get("desiredStatus")
    or pod.get("status")
    or pod.get("runtime", {}).get("status")
    or "UNKNOWN"
)
print(str(status).upper())
' "$json"
}

write_session() {
  local pod_id="$1"
  local started_epoch="$2"
  local file
  file="$(session_file)"
  python3 - <<PY
import json, pathlib
path = pathlib.Path("$file")
path.parent.mkdir(parents=True, exist_ok=True)
payload = {
    "pod_name": "$RUNPOD_POD_NAME",
    "pod_id": "$pod_id",
    "started_at_epoch": int("$started_epoch"),
    "hourly_rate_usd": float("$RUNPOD_HOURLY_RATE_USD"),
}
path.write_text(json.dumps(payload, indent=2) + "\\n")
PY
  info "session logged → $file"
}

read_session_field() {
  local field="$1"
  local file
  file="$(session_file)"
  [[ -f "$file" ]] || return 1
  python3 - <<PY
import json, pathlib, sys
data = json.loads(pathlib.Path("$file").read_text())
print(data["$field"])
PY
}

remove_session() {
  local file
  file="$(session_file)"
  [[ -f "$file" ]] && rm -f "$file"
}

format_duration() {
  local total_seconds="$1"
  python3 - <<PY
seconds = int("$total_seconds")
h, rem = divmod(seconds, 3600)
m, s = divmod(rem, 60)
parts = []
if h:
    parts.append(f"{h}h")
if m or (h and s):
    parts.append(f"{m}m")
parts.append(f"{s}s")
print(" ".join(parts))
PY
}

estimate_cost() {
  local seconds="$1"
  local rate="$2"
  python3 - <<PY
seconds = float("$seconds")
rate = float("$rate")
print(f"{(seconds / 3600.0) * rate:.4f}")
PY
}

print_cost_summary() {
  local started_epoch="$1"
  local ended_epoch="$2"
  local rate="$3"
  local elapsed=$((ended_epoch - started_epoch))
  (( elapsed >= 0 )) || elapsed=0
  local duration cost
  duration="$(format_duration "$elapsed")"
  cost="$(estimate_cost "$elapsed" "$rate")"

  echo
  echo "────────────────────────────────────────"
  echo "Pod:        $RUNPOD_POD_NAME"
  echo "Started:    $(date -r "$started_epoch" '+%Y-%m-%d %H:%M:%S %Z' 2>/dev/null || date -d "@$started_epoch" '+%Y-%m-%d %H:%M:%S %Z')"
  echo "Stopped:    $(date -r "$ended_epoch" '+%Y-%m-%d %H:%M:%S %Z' 2>/dev/null || date -d "@$ended_epoch" '+%Y-%m-%d %H:%M:%S %Z')"
  echo "Runtime:    $duration ($elapsed seconds)"
  echo "Rate:       \$${rate}/hr"
  echo "Est. cost:  \$${cost} USD (GPU compute only; storage billed separately while stopped)"
  echo "────────────────────────────────────────"
}

print_running_cost() {
  local started_epoch="$1"
  local rate="$2"
  local now
  now="$(date +%s)"
  local elapsed=$((now - started_epoch))
  (( elapsed >= 0 )) || elapsed=0
  local duration cost
  duration="$(format_duration "$elapsed")"
  cost="$(estimate_cost "$elapsed" "$rate")"
  echo "Running for $duration — estimated cost so far: \$${cost} USD @ \$${rate}/hr"
}

wait_for_running() {
  local pod_id="$1"
  local deadline=$(( $(date +%s) + RUNPOD_START_TIMEOUT_SEC ))
  info "waiting for pod $pod_id to reach RUNNING (timeout ${RUNPOD_START_TIMEOUT_SEC}s)..."
  while (( $(date +%s) < deadline )); do
    local status
    status="$(pod_status "$pod_id")"
    if [[ "$status" == "RUNNING" ]]; then
      info "pod is RUNNING"
      return 0
    fi
    sleep 5
  done
  die "pod did not reach RUNNING within ${RUNPOD_START_TIMEOUT_SEC}s (last status: $(pod_status "$pod_id"))"
}

print_ssh_hints() {
  local pod_id="$1"
  local json
  json="$("$RUNPOD_CLI" pod get "$pod_id" -o json 2>/dev/null || true)"
  [[ -n "$json" ]] || return 0

  SSH_KEY="$RUNPOD_SSH_KEY" python3 - <<'PY' "$json"
import json, os, sys

data = json.loads(sys.argv[1])
pod = data[0] if isinstance(data, list) else data.get("pod", data)
key = os.path.expanduser(os.environ.get("SSH_KEY", "~/.ssh/id_ed25519"))

runtime = pod.get("runtime") or {}
ports = runtime.get("ports") or pod.get("ports") or []

print("\nSSH connection hints:")
if pod.get("id"):
    print(f"  Pod ID: {pod['id']}")

# RunPod proxy SSH (no SCP/SFTP)
if runtime.get("sshUser") and runtime.get("sshHost"):
    user = runtime["sshUser"]
    host = runtime["sshHost"]
    print(f"  Proxy:  ssh {user}@{host} -i {key}")

# Direct TCP SSH (supports SCP/SFTP)
for entry in ports:
    if not isinstance(entry, dict):
        continue
    priv = entry.get("privatePort") or entry.get("containerPort")
    pub = entry.get("publicPort") or entry.get("hostPort")
    ip = entry.get("ip") or runtime.get("publicIp") or pod.get("publicIp")
    if priv == 22 and ip and pub:
        print(f"  Direct: ssh root@{ip} -p {pub} -i {key}")
        break
else:
    ip = runtime.get("publicIp") or pod.get("publicIp")
    if ip:
        print(f"  Direct: ssh root@{ip} -p <port> -i {key}  # check RunPod console for mapped SSH port")

print("\n  Note: proxy SSH does not support SCP/SFTP; use direct TCP for file transfers.")
PY
}
