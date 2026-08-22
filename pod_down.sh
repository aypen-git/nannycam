#!/usr/bin/env bash
# Stop a named RunPod GPU pod and print runtime + estimated cost.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/pod_lib.sh
source "$SCRIPT_DIR/scripts/pod_lib.sh"

load_dotenv
require_runpodctl

POD_ID="$(resolve_pod_id)"
STATUS="$(pod_status "$POD_ID")"
NOW="$(date +%s)"

info "pod '$RUNPOD_POD_NAME' ($POD_ID) — current status: $STATUS"

SESSION_START=""
SESSION_RATE="$RUNPOD_HOURLY_RATE_USD"
if [[ -f "$(session_file)" ]]; then
  SESSION_START="$(read_session_field started_at_epoch)"
  SESSION_RATE="$(read_session_field hourly_rate_usd 2>/dev/null || echo "$RUNPOD_HOURLY_RATE_USD")"
fi

case "$STATUS" in
  RUNNING)
    info "stopping pod..."
    "$RUNPOD_CLI" pod stop "$POD_ID"
    ;;
  EXITED|STOPPED)
    info "pod already stopped"
    ;;
  *)
    info "attempting stop (status: $STATUS)..."
    "$RUNPOD_CLI" pod stop "$POD_ID" || true
    ;;
esac

if [[ -n "$SESSION_START" ]]; then
  print_cost_summary "$SESSION_START" "$NOW" "$SESSION_RATE"
  remove_session
else
  echo
  echo "warning: no session file at $(session_file)" >&2
  echo "         cost estimate unavailable — run ./pod_up.sh before your next session." >&2
  echo
fi

info "pod stopped. Volume storage may still incur charges until the pod is terminated."
