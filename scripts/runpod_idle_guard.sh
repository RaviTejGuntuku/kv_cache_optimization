#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/runpod_idle_guard.sh [--env PATH] [--dry-run]
  scripts/runpod_idle_guard.sh --create [--env PATH] [--dry-run]
  scripts/runpod_idle_guard.sh --start [--env PATH] [--dry-run]
  scripts/runpod_idle_guard.sh --stop [--env PATH] [--dry-run]
  scripts/runpod_idle_guard.sh --bootstrap [--env PATH]
  scripts/runpod_idle_guard.sh --sync-up [--env PATH]
  scripts/runpod_idle_guard.sh --resolve-ssh [--env PATH]
  scripts/runpod_idle_guard.sh --session-deadline UNIX_SECONDS [--env PATH] [--dry-run]
  scripts/runpod_idle_guard.sh --terminate [--env PATH] [--dry-run]

Mac-side RunPod lifecycle guard.

Default mode:
  - Resolves the active pod's SSH host/port from the RunPod REST API.
  - Detects remote inactivity from process state + watched file mtimes.
  - After RUNPOD_IDLE_STOP_SECONDS, rsyncs remote data locally and stops the pod.
  - After RUNPOD_IDLE_EMAIL_SECONDS, sends one email reminder to terminate the pod.

Create mode:
  - Prints the requested A100/H100 + 300GB pod spec.
  - Requires interactive confirmation.
  - Creates the pod, waits for SSH, runs apt setup, and syncs local code to GPU.

Start mode:
  - Restarts the configured stopped pod after interactive confirmation.
  - Waits for SSH and resets stale inactivity state.

Terminate mode:
  - Resolves the pod from the API.
  - Requires typing DELETE <pod_id>.
  - Syncs remote data down when SSH is available, then stops and deletes the pod.
EOF
}

MODE="guard"
DRY_RUN=0
ENV_FILE="${RUNPOD_IDLE_GUARD_ENV:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --create)
      MODE="create"
      shift
      ;;
    --start)
      MODE="start"
      shift
      ;;
    --stop)
      MODE="stop"
      shift
      ;;
    --bootstrap)
      MODE="bootstrap"
      shift
      ;;
    --sync-up)
      MODE="sync-up"
      shift
      ;;
    --resolve-ssh)
      MODE="resolve-ssh"
      shift
      ;;
    --session-deadline)
      MODE="session-deadline"
      REQUESTED_STOP_AT="${2:?missing Unix deadline}"
      shift 2
      ;;
    --terminate|--destroy)
      MODE="terminate"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --env)
      ENV_FILE="${2:?missing --env path}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -n "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

require_env() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "Missing required env: $name" >&2
    exit 2
  fi
}

require_env RUNPOD_API_KEY
require_env RUNPOD_SSH_KEY

RUNPOD_POD_NAME="${RUNPOD_POD_NAME:-kv-cache-headroom}"
export RUNPOD_POD_NAME
REMOTE_WATCH_PATHS="${RUNPOD_REMOTE_WATCH_PATHS:-.}"
REMOTE_ARTIFACT_PATHS="${RUNPOD_REMOTE_ARTIFACT_PATHS:-}"
ACTIVE_PROCESS_REGEX="${RUNPOD_ACTIVE_PROCESS_REGEX:-nsys|vllm|VLLM::EngineCore|run_.*headroom|run_oracle0|run_baseline|run_marginal|python.*(headroom|oracle0|baseline|marginal|vllm)}"
IDLE_STOP_SECONDS="${RUNPOD_IDLE_STOP_SECONDS:-1800}"
IDLE_EMAIL_SECONDS="${RUNPOD_IDLE_EMAIL_SECONDS:-7200}"
STOPPED_TERMINATE_SECONDS="${RUNPOD_STOPPED_TERMINATE_SECONDS:-1800}"
STATE_DIR="${RUNPOD_STATE_DIR:-$HOME/.runpod_idle_guard}"
STATE_KEY="${RUNPOD_POD_ID:-$RUNPOD_POD_NAME}"
STATE_FILE="$STATE_DIR/${STATE_KEY}.state"
LOCK_DIR="$STATE_DIR/${STATE_KEY}.lock"
LOG_FILE="$STATE_DIR/${STATE_KEY}.log"
LOCAL_REPO_ROOT="${RUNPOD_LOCAL_REPO_ROOT:-$(pwd)}"
REMOTE_ROOT="${RUNPOD_REMOTE_ROOT:-/root/kv_cache_research}"
LOCAL_SYNC_ROOT="${RUNPOD_LOCAL_SYNC_ROOT:-$LOCAL_REPO_ROOT/archive/experiments/results/runpod_guard_sync}"
SYNC_UP_PATHS="${RUNPOD_SYNC_UP_PATHS:-AGENTS.md CLAUDE.md README.md benchmarking containers docs scripts experiments/specs datasets/synthetic datasets/processed/empirical_headroom}"

mkdir -p "$STATE_DIR"

log() {
  echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG_FILE" >&2
}

load_state() {
  INACTIVE_SINCE=""
  STOPPED_AT=""
  EMAILED_AT=""
  LAST_SYNC_AT=""
  ACTIVE_POD_ID=""
  SESSION_STOP_AT=""
  if [[ -f "$STATE_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$STATE_FILE"
  fi
}

save_state() {
  {
    printf 'INACTIVE_SINCE=%q\n' "${INACTIVE_SINCE:-}"
    printf 'STOPPED_AT=%q\n' "${STOPPED_AT:-}"
    printf 'EMAILED_AT=%q\n' "${EMAILED_AT:-}"
    printf 'LAST_SYNC_AT=%q\n' "${LAST_SYNC_AT:-}"
    printf 'ACTIVE_POD_ID=%q\n' "${RUNPOD_POD_ID:-${ACTIVE_POD_ID:-}}"
    printf 'SESSION_STOP_AT=%q\n' "${SESSION_STOP_AT:-}"
  } > "$STATE_FILE"
}

api_request() {
  local method="$1"
  local path="$2"
  local data="${3:-}"
  local args=(
    curl --silent --show-error
    --request "$method"
    --url "https://api.runpod.io/v2/$path"
    --header "Authorization: Bearer $RUNPOD_API_KEY"
  )
  if [[ -n "$data" ]]; then
    args+=(--header "Content-Type: application/json" --data "$data")
  fi
  local response_file status=0
  response_file="$(mktemp)"
  "${args[@]}" --fail-with-body --output "$response_file" || status=$?
  if [[ "$status" -eq 0 ]]; then
    cat "$response_file"
  else
    cat "$response_file" >&2
  fi
  rm -f "$response_file"
  return "$status"
}

extract_pod_summary() {
  local json_file
  json_file="$(mktemp)"
  cat > "$json_file"
  python3 - "$RUNPOD_POD_NAME" "$json_file" <<'PY'
import json
import sys
from pathlib import Path

preferred_name = sys.argv[1]
data = json.loads(Path(sys.argv[2]).read_text())
direct_pod = isinstance(data, dict) and "id" in data

if isinstance(data, list):
    pods = data
elif isinstance(data, dict):
    if "id" in data:
        pods = [data]
    else:
        pods = data.get("pods") or data.get("data") or data.get("items") or []
else:
    pods = []

def status(pod):
    return str(pod.get("desiredStatus") or pod.get("status") or "").upper()

def is_live(pod):
    return status(pod) not in {"TERMINATED", "DELETED"}

if not direct_pod:
    named = [pod for pod in pods if pod.get("name") == preferred_name and is_live(pod)]
    if len(named) == 1:
        pods = named
    elif len(named) > 1:
        print(
            f"Multiple live pods match RUNPOD_POD_NAME={preferred_name!r}; set RUNPOD_POD_ID.",
            file=sys.stderr,
        )
        sys.exit(4)
    else:
        print(
            f"No live RunPod pods found for RUNPOD_POD_NAME={preferred_name!r}; refusing unrelated pods.",
            file=sys.stderr,
        )
        sys.exit(3)

if not pods:
    sys.exit(3)

pod = pods[0]
port_mappings = pod.get("portMappings") or {}
direct = (pod.get("ssh") or {}).get("direct") or {}
ssh_port = direct.get("port") or port_mappings.get("22") or port_mappings.get(22) or ""
print(f"id={pod.get('id') or ''}")
print(f"name={pod.get('name') or ''}")
print(f"status={status(pod)}")
print(f"public_ip={direct.get('host') or pod.get('publicIp') or ''}")
print(f"ssh_port={ssh_port}")
print(f"cost_per_hr={pod.get('cost', pod.get('costPerHr') or pod.get('adjustedCostPerHr') or '')}")
print(f"gpu={((pod.get('gpu') or {}).get('displayName')) or ((pod.get('gpu') or {}).get('id')) or ''}")
PY
  rm -f "$json_file"
}

list_pods() {
  local page cursor="" path="pods" pages
  pages="$(mktemp)"
  while true; do
    if ! page="$(api_request GET "$path")"; then
      rm -f "$pages"
      return 1
    fi
    printf '%s\n' "$page" >> "$pages"
    cursor="$(printf '%s' "$page" | python3 -c 'import json,sys,urllib.parse; p=json.load(sys.stdin).get("pagination",{}); c=p.get("nextCursor"); assert not p.get("hasNextPage") or c, "Missing pagination cursor"; print(urllib.parse.quote(c,safe="") if p.get("hasNextPage") else "")')" || { rm -f "$pages"; return 1; }
    [[ -n "$cursor" ]] || break
    path="pods?cursor=$cursor"
  done
  python3 - "$pages" <<'PYLIST'
import json,sys
with open(sys.argv[1]) as f:
    print(json.dumps([pod for line in f for pod in json.loads(line)["pods"]]))
PYLIST
  rm -f "$pages"
}

resolve_pod() {
  load_state
  local pod_json
  local pod_id="${RUNPOD_POD_ID:-${ACTIVE_POD_ID:-}}"
  if [[ -n "$pod_id" ]]; then
    if ! pod_json="$(api_request GET "pods/$pod_id")"; then
      log "saved pod id $pod_id could not be resolved; falling back to pod list"
      ACTIVE_POD_ID=""
      RUNPOD_POD_ID=""
      pod_json="$(list_pods)"
    fi
  else
    pod_json="$(list_pods)"
  fi

  local summary
  if ! summary="$(printf '%s' "$pod_json" | extract_pod_summary)"; then
    echo "Could not resolve RunPod pod id." >&2
    return 1
  fi
  RUNPOD_POD_ID="$(awk -F= '$1=="id"{print $2}' <<< "$summary")"
  RUNPOD_SSH_HOST="$(awk -F= '$1=="public_ip"{print $2}' <<< "$summary")"
  RUNPOD_SSH_PORT="$(awk -F= '$1=="ssh_port"{print $2}' <<< "$summary")"
  RUNPOD_POD_STATUS="$(awk -F= '$1=="status"{print $2}' <<< "$summary")"
  RUNPOD_POD_GPU="$(awk -F= '$1=="gpu"{print $2}' <<< "$summary")"
  RUNPOD_POD_COST_PER_HR="$(awk -F= '$1=="cost_per_hr"{print $2}' <<< "$summary")"
  if [[ -z "$RUNPOD_POD_ID" ]]; then
    echo "Could not resolve RunPod pod id." >&2
    return 1
  fi
  save_state
}

require_ssh_endpoint() {
  resolve_pod
  if [[ -z "${RUNPOD_SSH_HOST:-}" || -z "${RUNPOD_SSH_PORT:-}" ]]; then
    echo "Pod $RUNPOD_POD_ID has no SSH endpoint yet. status=${RUNPOD_POD_STATUS:-unknown}" >&2
    exit 1
  fi
}

ssh_base() {
  ssh \
    -o BatchMode=yes \
    -o ConnectTimeout=15 \
    -o ServerAliveInterval=10 \
    -o ServerAliveCountMax=2 \
    -o StrictHostKeyChecking=accept-new \
    -i "$RUNPOD_SSH_KEY" \
    -p "$RUNPOD_SSH_PORT" \
    "root@$RUNPOD_SSH_HOST" \
    "$@"
}

rsync_ssh_arg() {
  printf "ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new -i %q -p %q" "$RUNPOD_SSH_KEY" "$RUNPOD_SSH_PORT"
}

remote_probe_script='
set -euo pipefail
root="$1"
regex="$2"
shift 2
now="$(date +%s)"
self_pid="$$"
active_count="$(ps -eo pid=,stat=,comm=,args= | awk -v regex="$regex" -v self_pid="$self_pid" "\$1 != self_pid && \$0 ~ regex && \$0 !~ /grep/ && \$0 !~ /runpod_idle_guard/ && \$0 !~ /bash -s --/ && \$0 !~ /awk -v regex/ { count++ } END { print count + 0 }")"
latest=0
for rel in "$@"; do
  if [[ "$rel" = /* ]]; then
    path="$rel"
  else
    path="$root/$rel"
  fi
  [[ -e "$path" ]] || continue
  mtime="$(find "$path" -xdev -type f -not -path "*/.git/*" -printf "%T@\n" 2>/dev/null | sort -nr | head -1 | cut -d. -f1 || true)"
  if [[ -n "$mtime" && "$mtime" -gt "$latest" ]]; then
    latest="$mtime"
  fi
done
if [[ "$latest" -eq 0 ]]; then
  idle_age=0
else
  idle_age=$((now - latest))
fi
printf "active_count=%s\nlatest_mtime=%s\nidle_age=%s\nnow=%s\n" "$active_count" "$latest" "$idle_age" "$now"
'

probe_remote() {
  local remote_args=()
  local path
  remote_args+=("$(printf '%q' "$REMOTE_ROOT")")
  remote_args+=("$(printf '%q' "$ACTIVE_PROCESS_REGEX")")
  # Word splitting is intended for REMOTE_WATCH_PATHS.
  # shellcheck disable=SC2086
  for path in $REMOTE_WATCH_PATHS; do
    remote_args+=("$(printf '%q' "$path")")
  done
  ssh_base "bash -s -- ${remote_args[*]}" <<< "$remote_probe_script"
}

sync_remote_to_local() {
  mkdir -p "$LOCAL_SYNC_ROOT"
  local dest="$LOCAL_SYNC_ROOT/$RUNPOD_POD_ID"
  mkdir -p "$dest"
  log "syncing root@$RUNPOD_SSH_HOST:$REMOTE_ROOT/ -> $dest/"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "dry-run: skipped rsync down"
    return
  fi
  local diff_file verify_file diff_count verify_count
  diff_file="$STATE_DIR/${RUNPOD_POD_ID}.pre_sync_diff"
  verify_file="$STATE_DIR/${RUNPOD_POD_ID}.post_sync_diff"
  rsync -azn --delete-delay --itemize-changes \
    --exclude '.git/' \
    --exclude '.venv*/' \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    -e "$(rsync_ssh_arg)" \
    "root@$RUNPOD_SSH_HOST:$REMOTE_ROOT/" "$dest/" > "$diff_file"
  diff_count="$(wc -l < "$diff_file" | tr -d ' ')"
  log "pre-sync diff entries=$diff_count details=$diff_file"
  rsync -az --delete-delay --partial \
    --exclude '.git/' \
    --exclude '.venv*/' \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    -e "$(rsync_ssh_arg)" \
    "root@$RUNPOD_SSH_HOST:$REMOTE_ROOT/" "$dest/"
  rsync -azn --delete-delay --itemize-changes \
    --exclude '.git/' \
    --exclude '.venv*/' \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    -e "$(rsync_ssh_arg)" \
    "root@$RUNPOD_SSH_HOST:$REMOTE_ROOT/" "$dest/" > "$verify_file"
  verify_count="$(wc -l < "$verify_file" | tr -d ' ')"
  log "post-sync verification diff entries=$verify_count details=$verify_file"
  if [[ "$verify_count" != "0" ]]; then
    log "post-sync verification failed; refusing lifecycle action"
    return 1
  fi

  local remote_path relative_path artifact_dest artifact_diff artifact_verify
  for remote_path in $REMOTE_ARTIFACT_PATHS; do
    if [[ "$remote_path" != /* ]]; then
      log "artifact sync path must be absolute: $remote_path"
      return 1
    fi
    if ! ssh_base "test -d $(printf '%q' "$remote_path")"; then
      log "artifact sync path does not exist; skipping: $remote_path"
      continue
    fi
    relative_path="${remote_path#/}"
    artifact_dest="$dest/__remote_paths/$relative_path"
    artifact_diff="$STATE_DIR/${RUNPOD_POD_ID}.${relative_path//\//_}.pre_sync_diff"
    artifact_verify="$STATE_DIR/${RUNPOD_POD_ID}.${relative_path//\//_}.post_sync_diff"
    mkdir -p "$artifact_dest"
    log "syncing artifact path root@$RUNPOD_SSH_HOST:$remote_path/ -> $artifact_dest/"
    rsync -azn --delete-delay --itemize-changes \
      -e "$(rsync_ssh_arg)" \
      "root@$RUNPOD_SSH_HOST:$remote_path/" "$artifact_dest/" > "$artifact_diff"
    rsync -az --delete-delay --partial \
      -e "$(rsync_ssh_arg)" \
      "root@$RUNPOD_SSH_HOST:$remote_path/" "$artifact_dest/"
    rsync -azn --delete-delay --itemize-changes \
      -e "$(rsync_ssh_arg)" \
      "root@$RUNPOD_SSH_HOST:$remote_path/" "$artifact_dest/" > "$artifact_verify"
    verify_count="$(wc -l < "$artifact_verify" | tr -d ' ')"
    log "artifact post-sync verification path=$remote_path diff_entries=$verify_count details=$artifact_verify"
    if [[ "$verify_count" != "0" ]]; then
      log "artifact post-sync verification failed; refusing lifecycle action"
      return 1
    fi
  done
}

sync_local_to_remote() {
  require_ssh_endpoint
  log "syncing local paths from $LOCAL_REPO_ROOT -> root@$RUNPOD_SSH_HOST:$REMOTE_ROOT"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "dry-run: skipped rsync up"
    return
  fi
  ssh_base "mkdir -p '$REMOTE_ROOT'"
  local path
  for path in $SYNC_UP_PATHS; do
    if [[ -e "$LOCAL_REPO_ROOT/$path" ]]; then
      log "sync-up path: $path"
      rsync -az --no-owner --no-group --delete-delay --partial \
        --exclude '.git/' \
        --exclude 'implementation/_build/' \
        --exclude 'implementation/build*/' \
        --exclude '.venv*/' \
        --exclude '__pycache__/' \
        --exclude '*.pyc' \
        -e "$(rsync_ssh_arg)" \
        "$LOCAL_REPO_ROOT/$path" "root@$RUNPOD_SSH_HOST:$REMOTE_ROOT/$(dirname "$path")/"
    else
      log "sync-up skipped missing path: $path"
    fi
  done
}

stop_pod() {
  if [[ "${RUNPOD_POD_STATUS:-}" == "EXITED" ]]; then
    log "RunPod pod $RUNPOD_POD_ID is already stopped"
    return
  fi
  log "stopping RunPod pod $RUNPOD_POD_ID"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "dry-run: skipped RunPod stop API"
    return
  fi
  api_request POST "pods/$RUNPOD_POD_ID/action" '{"action":"stop"}' >/dev/null
}

# Stop is reversible. Preserve disk data when sync fails; do not arm auto-delete.
stop_session() {
  load_state
  resolve_pod
  local synced=0 now
  now="$(date +%s)"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "dry-run: would sync and stop pod $RUNPOD_POD_ID (no deletion)"
    return
  fi
  if [[ "${RUNPOD_DEADLINE_STOP:-0}" == "1" ]]; then
    log "hard session deadline: stop immediately, retain disk for any unsynced artifacts"
  elif [[ -n "${RUNPOD_SSH_HOST:-}" && -n "${RUNPOD_SSH_PORT:-}" ]] && sync_remote_to_local; then
    synced=1
  else
    log "sync unavailable; stopping billing but retaining pod disk and disabling automatic deletion for this stop"
  fi
  stop_pod
  SESSION_STOP_AT=""
  if [[ "$synced" -eq 1 ]]; then
    STOPPED_AT="$now"; INACTIVE_SINCE="$now"; LAST_SYNC_AT="$now"
  else
    STOPPED_AT=""; INACTIVE_SINCE=""
  fi
  save_state
}

set_session_deadline() {
  if [[ ! "${REQUESTED_STOP_AT:-}" =~ ^[0-9]{10}$ ]] || [[ "$REQUESTED_STOP_AT" -le "$(date +%s)" ]]; then
    echo "Session deadline must be a future Unix timestamp." >&2
    exit 2
  fi
  if ! mkdir "$LOCK_DIR" 2>/dev/null; then
    echo "Another guard is running; retry after it finishes." >&2
    exit 1
  fi
  trap 'rmdir "$LOCK_DIR"' EXIT
  load_state
  resolve_pod
  printf 'Pod: %s; hourly price: %s; old deadline: %s; requested deadline: %s\n' \
    "$RUNPOD_POD_ID" "${RUNPOD_POD_COST_PER_HR:-unknown}" "${SESSION_STOP_AT:-unset}" "$REQUESTED_STOP_AT"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "dry-run: session deadline unchanged"
    return
  fi
  if [[ ! -t 0 ]]; then
    echo "--session-deadline requires an interactive terminal." >&2
    exit 2
  fi
  local answer
  read -r -p "Type DEADLINE $REQUESTED_STOP_AT to apply the approved session budget: " answer
  [[ "$answer" == "DEADLINE $REQUESTED_STOP_AT" ]] || { echo "Deadline change cancelled."; exit 1; }
  SESSION_STOP_AT="$REQUESTED_STOP_AT"
  save_state
  log "session deadline updated; inactivity protection remains enabled"
}

start_pod() {
  load_state
  resolve_pod
  echo "About to restart this RunPod pod:"
  printf '  pod_id: %s\n' "$RUNPOD_POD_ID"
  printf '  status: %s\n' "${RUNPOD_POD_STATUS:-unknown}"
  printf '  cost_per_hr: %s\n' "${RUNPOD_POD_COST_PER_HR:-unknown}"
  echo
  echo "This will resume billing immediately if startup succeeds."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "dry-run: skipped RunPod start API"
    return
  fi
  if [[ ! -t 0 ]]; then
    echo "--start requires an interactive terminal for confirmation." >&2
    exit 2
  fi
  local answer
  read -r -p "Type START to restart this pod: " answer
  if [[ "$answer" != "START" ]]; then
    echo "Restart cancelled."
    exit 1
  fi
  api_request POST "pods/$RUNPOD_POD_ID/action" '{"action":"start"}' >/dev/null
  ACTIVE_POD_ID="$RUNPOD_POD_ID"
  INACTIVE_SINCE=""
  STOPPED_AT=""
  EMAILED_AT=""
  LAST_SYNC_AT=""
  SESSION_STOP_AT=""
  if [[ "${RUNPOD_MAX_SESSION_SECONDS:-0}" -gt 0 ]]; then
    SESSION_STOP_AT="$(( $(date +%s) + RUNPOD_MAX_SESSION_SECONDS ))"
  fi
  save_state
  wait_for_ssh
  send_notification_if_configured \
    "RunPod pod restarted: $RUNPOD_POD_ID" \
    "RunPod pod $RUNPOD_POD_ID was restarted.\n\nName: $RUNPOD_POD_NAME\nSSH: root@$RUNPOD_SSH_HOST -p $RUNPOD_SSH_PORT"
}

delete_pod() {
  log "deleting RunPod pod $RUNPOD_POD_ID"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "dry-run: skipped RunPod delete API"
    return
  fi
  api_request DELETE "pods/$RUNPOD_POD_ID" >/dev/null
}

send_email() {
  require_env RUNPOD_NOTIFY_EMAIL
  local subject="$1"
  local body="$2"
  log "sending email reminder to $RUNPOD_NOTIFY_EMAIL"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "dry-run: skipped email: $subject"
    return
  fi
  if [[ -n "${RUNPOD_EMAIL_COMMAND:-}" ]]; then
    printf '%s\n' "$body" | "$RUNPOD_EMAIL_COMMAND" "$subject"
  elif command -v mail >/dev/null 2>&1; then
    printf '%s\n' "$body" | mail -s "$subject" "$RUNPOD_NOTIFY_EMAIL"
  else
    log "mail command not found; cannot send email"
    return 1
  fi
}

send_notification_if_configured() {
  local subject="$1"
  local body="$2"
  if [[ -z "${RUNPOD_NOTIFY_EMAIL:-}" ]]; then
    log "notification skipped; RUNPOD_NOTIFY_EMAIL is unset"
    return 0
  fi
  if ! send_email "$subject" "$body"; then
    log "notification failed: $subject"
  fi
}

create_payload() {
  export RUNPOD_CREATE_GPU_TYPES="${RUNPOD_CREATE_GPU_TYPES:-NVIDIA A100 80GB PCIe,NVIDIA A100-SXM4-80GB,NVIDIA H100 PCIe,NVIDIA H100 80GB HBM3}"
  export RUNPOD_CREATE_GPU_COUNT="${RUNPOD_CREATE_GPU_COUNT:-1}"
  export RUNPOD_CREATE_VOLUME_GB="${RUNPOD_CREATE_VOLUME_GB:-300}"
  export RUNPOD_CREATE_CONTAINER_DISK_GB="${RUNPOD_CREATE_CONTAINER_DISK_GB:-80}"
  export RUNPOD_CREATE_IMAGE="${RUNPOD_CREATE_IMAGE:-runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04}"
  export RUNPOD_CREATE_CLOUD_TYPE="${RUNPOD_CREATE_CLOUD_TYPE:-SECURE}"
  export RUNPOD_CREATE_INTERRUPTIBLE="${RUNPOD_CREATE_INTERRUPTIBLE:-false}"
  export RUNPOD_CREATE_MIN_VCPU_PER_GPU="${RUNPOD_CREATE_MIN_VCPU_PER_GPU:-8}"
  export RUNPOD_CREATE_MIN_RAM_PER_GPU="${RUNPOD_CREATE_MIN_RAM_PER_GPU:-32}"
  python3 - <<'PY'
import json
import os

gpu_types = [item.strip() for item in os.environ["RUNPOD_CREATE_GPU_TYPES"].split(",") if item.strip()]
gpu_count = int(os.environ["RUNPOD_CREATE_GPU_COUNT"])
if gpu_count < 1:
    raise SystemExit("GPU count must be positive")
if len(gpu_types) != 1:
    raise SystemExit("RunPod v2 requires exactly one RUNPOD_CREATE_GPU_TYPES id")
if os.environ.get("RUNPOD_CREATE_INTERRUPTIBLE", "false").lower() != "false":
    raise SystemExit("Interruptible creation is not supported by this v2 guard")
payload = {
    "name": os.environ.get("RUNPOD_POD_NAME", "kv-cache-headroom"),
    "cloud": os.environ.get("RUNPOD_CREATE_CLOUD_TYPE", "SECURE"),
    "gpu": {"id": gpu_types[0], "count": gpu_count,
            "minVcpuCountPerGpu": int(os.environ["RUNPOD_CREATE_MIN_VCPU_PER_GPU"]),
            "minRamPerGpu": int(os.environ["RUNPOD_CREATE_MIN_RAM_PER_GPU"])},
    "image": os.environ["RUNPOD_CREATE_IMAGE"],
    "disk": int(os.environ["RUNPOD_CREATE_CONTAINER_DISK_GB"]),
    "mounts": {"persistent": {"size": int(os.environ["RUNPOD_CREATE_VOLUME_GB"]), "path": "/workspace"}},
    "ports": ["22/tcp"],
    "startSsh": True,
}
if os.environ.get("RUNPOD_NETWORK_VOLUME_ID"):
    payload["mounts"] = {"network": [{"id": os.environ["RUNPOD_NETWORK_VOLUME_ID"], "path": "/workspace"}]}
print(json.dumps(payload, indent=2, sort_keys=True))
PY
}

extract_created_pod_id() {
  local json_file
  json_file="$(mktemp)"
  cat > "$json_file"
  python3 - "$json_file" <<'PY'
import json
import sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text())
pod_id = data.get("id") if isinstance(data, dict) else None
if not pod_id:
    raise SystemExit("RunPod create response did not include pod id")
print(pod_id)
PY
  rm -f "$json_file"
}

wait_for_ssh() {
  local deadline="$(( $(date +%s) + ${RUNPOD_CREATE_WAIT_SECONDS:-900} ))"
  while [[ "$(date +%s)" -lt "$deadline" ]]; do
    resolve_pod || true
    if [[ -n "${RUNPOD_SSH_HOST:-}" && -n "${RUNPOD_SSH_PORT:-}" ]]; then
      log "probing SSH root@$RUNPOD_SSH_HOST -p $RUNPOD_SSH_PORT"
      if ssh_base "true" >/dev/null 2>&1; then
        log "SSH ready for pod $RUNPOD_POD_ID"
        return 0
      fi
    else
      log "waiting for publicIp/portMappings. status=${RUNPOD_POD_STATUS:-unknown}"
    fi
    sleep 15
  done
  echo "Timed out waiting for SSH for pod $RUNPOD_POD_ID" >&2
  exit 1
}

bootstrap_remote() {
  require_ssh_endpoint
  log "running remote apt bootstrap"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "dry-run: skipped remote apt bootstrap"
    return
  fi
  ssh_base "export DEBIAN_FRONTEND=noninteractive; apt-get update && apt-get upgrade -y && apt-get install -y libnuma1 rsync sudo"
}

create_pod() {
  local payload
  payload="$(create_payload)"
  echo "About to create this RunPod pod:"
  echo "$payload"
  echo
  echo "This will start billing immediately if creation succeeds."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "dry-run: skipped create"
    return
  fi
  if [[ ! -t 0 ]]; then
    echo "--create requires an interactive terminal for confirmation." >&2
    exit 2
  fi
  read -r -p "Type CREATE to create this pod: " answer
  if [[ "$answer" != "CREATE" ]]; then
    echo "Creation cancelled."
    exit 1
  fi
  local response
  response="$(api_request POST "pods" "$payload")"
  RUNPOD_POD_ID="$(printf '%s' "$response" | extract_created_pod_id)"
  ACTIVE_POD_ID="$RUNPOD_POD_ID"
  # A new pod must not inherit inactivity from a previously terminated pod
  # that used the same configured name/state file.
  INACTIVE_SINCE=""
  STOPPED_AT=""
  EMAILED_AT=""
  LAST_SYNC_AT=""
  SESSION_STOP_AT=""
  if [[ "${RUNPOD_MAX_SESSION_SECONDS:-0}" -gt 0 ]]; then
    SESSION_STOP_AT="$(( $(date +%s) + RUNPOD_MAX_SESSION_SECONDS ))"
  fi
  save_state
  log "created pod $RUNPOD_POD_ID"
  wait_for_ssh
  bootstrap_remote
  sync_local_to_remote
  send_notification_if_configured \
    "RunPod pod created: $RUNPOD_POD_ID" \
    "RunPod pod $RUNPOD_POD_ID was created and bootstrapped.

Name: $RUNPOD_POD_NAME
GPU: ${RUNPOD_POD_GPU:-unknown}
Cost/hr: ${RUNPOD_POD_COST_PER_HR:-unknown}
SSH: root@$RUNPOD_SSH_HOST -p $RUNPOD_SSH_PORT

The idle guard is expected to stop inactive pods after $((IDLE_STOP_SECONDS / 60)) minutes."
  echo "Created and bootstrapped pod $RUNPOD_POD_ID"
  echo "SSH: ssh root@$RUNPOD_SSH_HOST -p $RUNPOD_SSH_PORT -i $RUNPOD_SSH_KEY"
}

terminate_pod() {
  resolve_pod

  echo "About to permanently delete this RunPod pod:"
  printf '  pod_id: %s\n' "$RUNPOD_POD_ID"
  printf '  status: %s\n' "${RUNPOD_POD_STATUS:-unknown}"
  printf '  gpu: %s\n' "${RUNPOD_POD_GPU:-unknown}"
  printf '  cost_per_hr: %s\n' "${RUNPOD_POD_COST_PER_HR:-unknown}"
  if [[ -n "${RUNPOD_SSH_HOST:-}" && -n "${RUNPOD_SSH_PORT:-}" ]]; then
    printf '  ssh: root@%s -p %s\n' "$RUNPOD_SSH_HOST" "$RUNPOD_SSH_PORT"
  else
    printf '  ssh: unavailable\n'
  fi
  echo
  echo "This is destructive. RunPod deletion can remove pod-attached data that was not synced or stored on a network volume."
  echo "Expected confirmation: DELETE $RUNPOD_POD_ID"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "dry-run: skipped terminate confirmation, sync, stop, and delete"
    return
  fi
  if [[ ! -t 0 ]]; then
    echo "--terminate requires an interactive terminal for confirmation." >&2
    exit 2
  fi

  local answer
  read -r -p "Type DELETE $RUNPOD_POD_ID to terminate this pod: " answer
  if [[ "$answer" != "DELETE $RUNPOD_POD_ID" ]]; then
    echo "Termination cancelled."
    exit 1
  fi

  local now
  now="$(date +%s)"
  if [[ "${RUNPOD_TERMINATE_SYNC_BEFORE_DELETE:-1}" != "0" ]]; then
    if [[ -n "${RUNPOD_SSH_HOST:-}" && -n "${RUNPOD_SSH_PORT:-}" ]]; then
      if sync_remote_to_local; then
        LAST_SYNC_AT="$now"
        save_state
      else
        echo "Sync failed; refusing to delete. Set RUNPOD_TERMINATE_SYNC_BEFORE_DELETE=0 only if you accept data loss risk." >&2
        exit 1
      fi
    else
      echo "No SSH endpoint is available, so sync-before-delete cannot run." >&2
      echo "Set RUNPOD_TERMINATE_SYNC_BEFORE_DELETE=0 and rerun if you still want to delete this stopped/unreachable pod." >&2
      exit 1
    fi
  fi

  stop_pod || true
  delete_pod
  send_notification_if_configured \
    "RunPod pod deleted: $RUNPOD_POD_ID" \
    "RunPod pod $RUNPOD_POD_ID was deleted.

Name: $RUNPOD_POD_NAME
Last sync: ${LAST_SYNC_AT:-unknown}
Local sync root: $LOCAL_SYNC_ROOT/$RUNPOD_POD_ID"
  rm -f "$STATE_FILE"
  echo "Deleted RunPod pod $RUNPOD_POD_ID"
}

auto_delete_stopped_pod() {
  local now="$1"
  local stopped_for
  RUNPOD_POD_ID="${RUNPOD_POD_ID:-${ACTIVE_POD_ID:-}}"
  if [[ -z "${RUNPOD_POD_ID:-}" || -z "${STOPPED_AT:-}" ]]; then
    return 0
  fi
  stopped_for="$((now - STOPPED_AT))"
  if [[ "$stopped_for" -lt "$STOPPED_TERMINATE_SECONDS" ]]; then
    log "stopped_for=${stopped_for}s terminate_threshold=${STOPPED_TERMINATE_SECONDS}s"
    return 0
  fi
  log "auto-terminating stopped RunPod pod $RUNPOD_POD_ID after ${stopped_for}s stopped"
  delete_pod
  send_notification_if_configured \
    "RunPod pod auto-terminated: $RUNPOD_POD_ID" \
    "RunPod pod $RUNPOD_POD_ID was automatically terminated after being stopped for $((stopped_for / 60)) minutes.

Name: $RUNPOD_POD_NAME
Last sync: ${LAST_SYNC_AT:-unknown}
Local sync root: $LOCAL_SYNC_ROOT/$RUNPOD_POD_ID"
  rm -f "$STATE_FILE"
  exit 0
}

guard_mode() {
  require_env RUNPOD_NOTIFY_EMAIL
  mkdir -p "$LOCAL_SYNC_ROOT"
  if ! mkdir "$LOCK_DIR" 2>/dev/null; then
    log "another guard is already running"
    exit 0
  fi
  trap 'rmdir "$LOCK_DIR"' EXIT

  load_state
  local now probe active_count idle_age inactive_for
  now="$(date +%s)"

  if [[ -n "${SESSION_STOP_AT:-}" && "$now" -ge "$SESSION_STOP_AT" ]]; then
    log "approved session deadline reached"
    RUNPOD_DEADLINE_STOP=1 stop_session
    exit 0
  fi

  if ! resolve_pod 2>>"$LOG_FILE"; then
    if [[ -n "${STOPPED_AT:-}" && -n "${INACTIVE_SINCE:-}" ]]; then
      active_count="0"
      idle_age="$((now - INACTIVE_SINCE))"
      log "could not resolve stopped pod; using local idle state idle_age=${idle_age}s"
    else
      log "no resolvable RunPod pod; nothing to guard"
      exit 0
    fi
  elif [[ -z "${RUNPOD_SSH_HOST:-}" || -z "${RUNPOD_SSH_PORT:-}" ]]; then
    if [[ -n "${STOPPED_AT:-}" && -n "${INACTIVE_SINCE:-}" ]]; then
      active_count="0"
      idle_age="$((now - INACTIVE_SINCE))"
      log "pod has no SSH endpoint after stop; using local idle state idle_age=${idle_age}s"
    else
      log "pod has no SSH endpoint yet. status=${RUNPOD_POD_STATUS:-unknown}"
      exit 1
    fi
  elif probe="$(probe_remote 2>>"$LOG_FILE")"; then
    active_count="$(awk -F= '$1=="active_count"{print $2}' <<< "$probe")"
    idle_age="$(awk -F= '$1=="idle_age"{print $2}' <<< "$probe")"
    now="$(awk -F= '$1=="now"{print $2}' <<< "$probe")"
    log "probe pod=$RUNPOD_POD_ID active_count=$active_count idle_age=${idle_age}s"
  else
    if [[ -n "${STOPPED_AT:-}" && -n "${INACTIVE_SINCE:-}" ]]; then
      active_count="0"
      idle_age="$((now - INACTIVE_SINCE))"
      log "probe failed after pod stop; using local idle state idle_age=${idle_age}s"
    else
      log "probe failed before pod was stopped; leaving state unchanged"
      exit 1
    fi
  fi

  if [[ "$active_count" != "0" ]]; then
    INACTIVE_SINCE=""
    STOPPED_AT=""
    EMAILED_AT=""
    save_state
    log "active processes found; reset idle state"
    exit 0
  fi

  # The remote mtime probe is authoritative. Refreshing this on every
  # successful idle probe prevents an old idle interval from surviving new
  # experiment output and stopping an active/recently-active pod.
  INACTIVE_SINCE="$((now - idle_age))"

  inactive_for="$((now - INACTIVE_SINCE))"
  log "inactive_for=${inactive_for}s stop_threshold=${IDLE_STOP_SECONDS}s stopped_terminate_threshold=${STOPPED_TERMINATE_SECONDS}s email_threshold=${IDLE_EMAIL_SECONDS}s"

  auto_delete_stopped_pod "$now"

  if [[ -z "${STOPPED_AT:-}" && "$inactive_for" -ge "$IDLE_STOP_SECONDS" ]]; then
    sync_remote_to_local
    LAST_SYNC_AT="$now"
    stop_pod
    send_notification_if_configured \
      "RunPod pod stopped: $RUNPOD_POD_ID" \
      "RunPod pod $RUNPOD_POD_ID was stopped after $((inactive_for / 60)) minutes of inactivity.

Name: $RUNPOD_POD_NAME
Local sync root: $LOCAL_SYNC_ROOT/$RUNPOD_POD_ID

Stopped pods can still accrue storage charges. Terminate it manually when you no longer need the pod-attached data."
    STOPPED_AT="$now"
    save_state
  fi

  if [[ -z "${EMAILED_AT:-}" && "$inactive_for" -ge "$IDLE_EMAIL_SECONDS" ]]; then
    local body
    body="RunPod pod $RUNPOD_POD_ID has been inactive for $((inactive_for / 60)) minutes.

I already attempted to sync $REMOTE_ROOT to:
  $LOCAL_SYNC_ROOT/$RUNPOD_POD_ID

I also attempted to stop the pod after $((IDLE_STOP_SECONDS / 60)) minutes.

Please open RunPod and terminate the pod if you no longer need it. Stopped pods can still accrue storage charges."
    send_email "Terminate idle RunPod pod $RUNPOD_POD_ID" "$body"
    EMAILED_AT="$now"
    save_state
  fi

  save_state
}

case "$MODE" in
  create)
    create_pod
    ;;
  start)
    start_pod
    ;;
  stop)
    if ! mkdir "$LOCK_DIR" 2>/dev/null; then
      echo "Another guard is running; retry after it finishes." >&2
      exit 1
    fi
    trap 'rmdir "$LOCK_DIR"' EXIT
    stop_session
    ;;
  bootstrap)
    bootstrap_remote
    ;;
  sync-up)
    sync_local_to_remote
    ;;
  resolve-ssh)
    require_ssh_endpoint
    printf 'RUNPOD_POD_ID=%s\nRUNPOD_SSH_HOST=%s\nRUNPOD_SSH_PORT=%s\nRUNPOD_POD_STATUS=%s\nRUNPOD_POD_GPU=%s\nRUNPOD_POD_COST_PER_HR=%s\n' \
      "$RUNPOD_POD_ID" "$RUNPOD_SSH_HOST" "$RUNPOD_SSH_PORT" "${RUNPOD_POD_STATUS:-}" "${RUNPOD_POD_GPU:-}" "${RUNPOD_POD_COST_PER_HR:-}"
    ;;
  session-deadline)
    set_session_deadline
    ;;
  terminate)
    terminate_pod
    ;;
  guard)
    guard_mode
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    exit 2
    ;;
esac
