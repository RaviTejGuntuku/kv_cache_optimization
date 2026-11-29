#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: $0 <vista-user> <1|2> <absolute-remote-result-dir> [local-parent]" >&2
  exit 1
fi

VISTA_USER="$1"
STUDY="$2"
REMOTE_RESULT_DIR="$3"
LOCAL_PARENT="${4:-experiments/results}"
REMOTE_HOST="${REMOTE_HOST:-vista.tacc.utexas.edu}"
if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="$PYTHON"
elif [[ -x "$ROOT_DIR/.venv-analysis/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/.venv-analysis/bin/python"
else
  PYTHON_BIN="python3"
fi

if [[ "$STUDY" != "1" && "$STUDY" != "2" ]]; then
  echo "Study must be 1 or 2" >&2
  exit 1
fi
if [[ "$REMOTE_RESULT_DIR" != /* || "$REMOTE_RESULT_DIR" == *"'"* || "$REMOTE_RESULT_DIR" == *$'\n'* ]]; then
  echo "Remote result directory must be a safe absolute path" >&2
  exit 1
fi
if ! command -v rsync >/dev/null 2>&1; then
  echo "rsync is required" >&2
  exit 1
fi

DESTINATION="$LOCAL_PARENT/$(basename "$REMOTE_RESULT_DIR")"
ANALYSIS_DIR="$DESTINATION/analysis"

cleanup_failed_analysis() {
  local exit_status=$?
  if [[ $exit_status -ne 0 ]]; then
    rm -rf -- "$ANALYSIS_DIR"
    echo "Analysis failed; removed partial local artifacts: $ANALYSIS_DIR" >&2
  fi
  exit "$exit_status"
}

trap cleanup_failed_analysis EXIT

mkdir -p "$DESTINATION"
rsync -avh --progress \
  "${VISTA_USER}@${REMOTE_HOST}:${REMOTE_RESULT_DIR}/" \
  "$DESTINATION/"

"$PYTHON_BIN" benchmarking/setup/finalize_headroom_results.py --verify "$DESTINATION"

if [[ "$STUDY" == "1" ]]; then
  RUN_ARGS=()
  for run_dir in "$DESTINATION"/lmcache_b* "$DESTINATION"/hbm_oracle_b*; do
    if [[ -d "$run_dir" ]]; then
      RUN_ARGS+=(--run-dir "$run_dir")
    fi
  done
  if [[ ${#RUN_ARGS[@]} -eq 0 ]]; then
    echo "No Headroom 1 condition directories found under $DESTINATION" >&2
    exit 1
  fi
  "$PYTHON_BIN" benchmarking/analysis_scripts/analyze_headroom_1.py \
    "${RUN_ARGS[@]}" \
    --output-dir "$ANALYSIS_DIR"
else
  "$PYTHON_BIN" benchmarking/analysis_scripts/analyze_headroom_2.py \
    --run-dir "$DESTINATION" \
    --output-dir "$ANALYSIS_DIR"
fi

trap - EXIT
echo "Verified GPU artifacts and generated local graphs under: $DESTINATION"
