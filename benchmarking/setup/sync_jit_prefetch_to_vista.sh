#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TACC_USER="${1:?Usage: sync_jit_prefetch_to_vista.sh <username> [remote_dir]}"
REMOTE_HOST="${REMOTE_HOST:-vista.tacc.utexas.edu}"
REMOTE_DIR="${2:-}"
REMOTE_TARGET="${TACC_USER}@${REMOTE_HOST}"

if [[ "$REMOTE_TARGET" != "ravitejg@vista.tacc.utexas.edu" ]]; then
  echo "This repository's Vista workflow requires ravitejg@vista.tacc.utexas.edu" >&2
  exit 1
fi

CONTROL_DIR="${VISTA_SSH_CONTROL_DIR:-/tmp/kv-cache-vista-${UID}}"
CONTROL_PATH="${VISTA_SSH_CONTROL_PATH:-${CONTROL_DIR}/master}"
mkdir -p "$CONTROL_DIR"
chmod 700 "$CONTROL_DIR"

if ! ssh -S "$CONTROL_PATH" -O check "$REMOTE_TARGET" >/dev/null 2>&1; then
  echo "Opening one reusable Vista SSH session. TACC may request password and MFA once." >&2
  ssh -M -S "$CONTROL_PATH" -o ControlPersist=8h \
    -o ServerAliveInterval=60 -o ServerAliveCountMax=3 -Nf "$REMOTE_TARGET"
fi

SSH_ARGS=(-S "$CONTROL_PATH" -o BatchMode=yes)
RSYNC_SSH="ssh -S ${CONTROL_PATH} -o BatchMode=yes"
if [[ -z "$REMOTE_DIR" ]]; then
  REMOTE_SCRATCH="$(
    ssh "${SSH_ARGS[@]}" "$REMOTE_TARGET" 'bash -l -c '\''printf "%s" "$SCRATCH"'\'''
  )"
  REMOTE_DIR="$REMOTE_SCRATCH/kv_cache_research"
fi
if [[ "$REMOTE_DIR" != /* || "$REMOTE_DIR" == *"'"* || "$REMOTE_DIR" == *$'\n'* ]]; then
  echo "Remote directory must be a safe absolute path: $REMOTE_DIR" >&2
  exit 1
fi

ssh "${SSH_ARGS[@]}" "$REMOTE_TARGET" "mkdir -p -- '$REMOTE_DIR'"
rsync -avh --progress --prune-empty-dirs \
  -e "$RSYNC_SSH" \
  --filter='+ /benchmarking/' \
  --filter='+ /benchmarking/asap_prefetch/***' \
  --filter='+ /benchmarking/jit_prefetch/***' \
  --filter='+ /benchmarking/runners/' \
  --filter='+ /benchmarking/runners/run_asap_prefetch_study.py' \
  --filter='+ /benchmarking/analysis_scripts/' \
  --filter='+ /benchmarking/analysis_scripts/analyze_jit_prefetch_study.py' \
  --filter='+ /benchmarking/setup/' \
  --filter='+ /benchmarking/setup/finalize_headroom_results.py' \
  --filter='+ /benchmarking/setup/validate_asap_prefetch_results.py' \
  --filter='+ /benchmarking/setup/validate_asap_prefetch_runtime.py' \
  --filter='+ /benchmarking/setup/validate_jit_prefetch_results.py' \
  --filter='+ /containers/' \
  --filter='+ /containers/patches/' \
  --filter='+ /containers/patches/sglang_jit_prefetch.patch' \
  --filter='+ /containers/vista_jit_prefetch.slurm' \
  --filter='+ /containers/vista_jit_prefetch_pilot.slurm' \
  --filter='+ /containers/lmcache_asap_prefetch.yaml' \
  --filter='+ /scripts/' \
  --filter='+ /scripts/prepare_vista_asap_prefetch_runtime.sh' \
  --filter='+ /scripts/execute_asap_prefetch_study_on_allocated_vista.sh' \
  --filter='+ /scripts/execute_jit_prefetch_study_on_allocated_vista.sh' \
  --filter='+ /experiments/' \
  --filter='+ /experiments/specs/' \
  --filter='+ /experiments/specs/jit_prefetch_headroom/***' \
  --filter='- *' \
  "$ROOT_DIR/" "${REMOTE_TARGET}:${REMOTE_DIR}/"

printf 'Synced JIT prefetch study to %s:%s\n' "$REMOTE_TARGET" "$REMOTE_DIR"
