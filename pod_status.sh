#!/usr/bin/env bash
# Print current pod status, elapsed runtime, and estimated cost (budget guardrail).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/pod_lib.sh
source "$SCRIPT_DIR/scripts/pod_lib.sh"

load_dotenv
require_runpodctl

POD_ID="$(resolve_pod_id)"
STATUS="$(pod_status "$POD_ID")"

echo "Pod:    $RUNPOD_POD_NAME ($POD_ID)"
echo "Status: $STATUS"
echo "Rate:   \$${RUNPOD_HOURLY_RATE_USD}/hr"

if [[ "$STATUS" == "RUNNING" ]]; then
  if SESSION_START="$(read_session_field started_at_epoch 2>/dev/null)"; then
    print_running_cost "$SESSION_START" "$(read_session_field hourly_rate_usd 2>/dev/null || echo "$RUNPOD_HOURLY_RATE_USD")"
  else
    echo "No local session file — run ./pod_up.sh to start cost tracking."
  fi
  print_ssh_hints "$POD_ID"
else
  echo "Pod is not running."
fi
