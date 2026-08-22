#!/usr/bin/env bash
# Start a named RunPod GPU pod and log the session start time for cost tracking.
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

case "$STATUS" in
  RUNNING)
    if SESSION_START="$(read_session_field started_at_epoch 2>/dev/null)"; then
      info "pod already running (session started earlier)"
      print_running_cost "$SESSION_START" "$RUNPOD_HOURLY_RATE_USD"
    else
      info "pod already running but no local session file — logging start time now"
      write_session "$POD_ID" "$NOW"
      print_running_cost "$NOW" "$RUNPOD_HOURLY_RATE_USD"
    fi
    ;;
  EXITED|STOPPED|CREATED|*)
    if [[ "$STATUS" != "EXITED" && "$STATUS" != "STOPPED" && "$STATUS" != "CREATED" ]]; then
      info "starting from status: $STATUS"
    fi
    if [[ -n "$RUNPOD_SPOT_BID" ]]; then
      info "starting spot pod (bid \$${RUNPOD_SPOT_BID}/hr)..."
      "$RUNPOD_CLI" pod start "$POD_ID" --bid="$RUNPOD_SPOT_BID"
    else
      info "starting pod..."
      "$RUNPOD_CLI" pod start "$POD_ID"
    fi
    wait_for_running "$POD_ID"
    write_session "$POD_ID" "$NOW"
    print_running_cost "$NOW" "$RUNPOD_HOURLY_RATE_USD"
    ;;
esac

print_ssh_hints "$POD_ID"
