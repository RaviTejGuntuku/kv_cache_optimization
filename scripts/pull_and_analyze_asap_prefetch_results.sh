#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TACC_USER="${1:?Usage: pull_and_analyze_asap_prefetch_results.sh <username> <remote_result_dir>}"
REMOTE_RESULT="${2:?Usage: pull_and_analyze_asap_prefetch_results.sh <username> <remote_result_dir>}"
REMOTE_HOST="${REMOTE_HOST:-vista.tacc.utexas.edu}"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv-analysis}"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "Analysis virtual environment missing: $VENV_DIR" >&2
  exit 1
fi
RESULT_NAME="$(basename "$REMOTE_RESULT")"
LOCAL_RESULT="$ROOT_DIR/experiments/results/$RESULT_NAME"
mkdir -p "$ROOT_DIR/experiments/results"
if [[ -e "$LOCAL_RESULT" ]]; then
  echo "Refusing to merge into existing result directory: $LOCAL_RESULT" >&2
  exit 1
fi

rsync -avh --progress \
  "${TACC_USER}@${REMOTE_HOST}:${REMOTE_RESULT%/}" \
  "$ROOT_DIR/experiments/results/"

"$VENV_DIR/bin/python" \
  "$ROOT_DIR/benchmarking/setup/finalize_headroom_results.py" \
  "$LOCAL_RESULT" --verify
"$VENV_DIR/bin/python" \
  "$ROOT_DIR/benchmarking/analysis_scripts/analyze_asap_prefetch_study.py" \
  "$LOCAL_RESULT" --output "$LOCAL_RESULT/analysis"

printf 'Verified raw data and wrote graphs to %s\n' "$LOCAL_RESULT/analysis"
