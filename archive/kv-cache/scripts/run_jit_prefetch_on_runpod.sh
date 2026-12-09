#!/usr/bin/env bash
set -Eeuo pipefail

trap 'status=$?; printf "RunPod JIT workflow failed (exit=%s line=%s command=%s)\n" "$status" "$LINENO" "$BASH_COMMAND" >&2' ERR

REPO_ROOT="${RUNPOD_REMOTE_ROOT:-/root/kv_cache_research}"
VENV_ROOT="${ASAP_VENV_ROOT:-/opt/asap-venv}"
OUTPUT_BASE="${OUTPUT_BASE:-/workspace/headroom_results}"
HF_HOME="${HF_HOME:-/workspace/hf_home}"
RUN_ID="${RUN_ID:-runpod-$(date -u +%Y%m%dT%H%M%SZ)}"
MODE="${MODE:-pilot}"

if [[ "$MODE" != "pilot" && "$MODE" != "full" ]]; then
  echo "MODE must be pilot or full." >&2
  exit 1
fi

cd "$REPO_ROOT"
bash scripts/prepare_runpod_asap_prefetch_runtime.sh
mkdir -p "$OUTPUT_BASE" "$HF_HOME"

if [[ "$MODE" == "pilot" ]]; then
  MAX_MEASUREMENT_SECONDS="${MAX_MEASUREMENT_SECONDS:-3000}"
else
  MAX_MEASUREMENT_SECONDS="${MAX_MEASUREMENT_SECONDS:-6000}"
  if [[ -z "${PILOT_VALIDATION_PATH:-}" ]]; then
    echo "Full mode requires PILOT_VALIDATION_PATH from the passing JIT pilot." >&2
    exit 1
  fi
  "$VENV_ROOT/bin/python" - "$PILOT_VALIDATION_PATH" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if not report.get("valid"):
    raise SystemExit("JIT pilot validation did not pass")
if float(report.get("projected_full_seconds", float("inf"))) > 6000:
    raise SystemExit("JIT pilot projects more than the 6000-second full budget")
PY
fi

echo "Starting guarded RunPod JIT $MODE run: Oracle, HiCache, JIT."
env \
  RUN_ENVIRONMENT=runpod \
  VIRTUAL_ENV="$VENV_ROOT" \
  PATH="$VENV_ROOT/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin" \
  PYTHONPATH="$REPO_ROOT:/opt/sglang/python" \
  LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu" \
  HF_HOME="$HF_HOME" \
  WORKSPACE_ROOT="$REPO_ROOT" \
  OUTPUT_BASE="$OUTPUT_BASE" \
  MODE="$MODE" \
  RUN_ID="$RUN_ID" \
  MAX_MEASUREMENT_SECONDS="$MAX_MEASUREMENT_SECONDS" \
  FULL_BUDGET_SECONDS=6000 \
  bash scripts/execute_jit_prefetch_study_on_allocated_vista.sh

echo "RunPod JIT $MODE complete: $OUTPUT_BASE/${RUN_ID}__jit_prefetch_${MODE}"
