#!/usr/bin/env bash
set -Eeuo pipefail

trap 'status=$?; printf "RunPod headroom workflow failed (exit=%s line=%s command=%s)\n" "$status" "$LINENO" "$BASH_COMMAND" >&2' ERR

REPO_ROOT="${RUNPOD_REMOTE_ROOT:-/root/kv_cache_research}"
VENV_ROOT="${ASAP_VENV_ROOT:-/opt/asap-venv}"
OUTPUT_BASE="${OUTPUT_BASE:-/workspace/asap_prefetch_results}"
HF_HOME="${HF_HOME:-/workspace/hf_home}"
RUN_ID="${RUN_ID:-runpod-$(date -u +%Y%m%dT%H%M%SZ)}"
MODE="${MODE:-pilot}"
MAX_FULL_SECONDS="${MAX_FULL_SECONDS:-10800}"
SHORT_TRANSITION="${SHORT_TRANSITION:-1}"
case "$SHORT_TRANSITION" in
  1) FULL_PROJECTION_KEY="B_1_4_16_32_short_transition" ;;
  0) FULL_PROJECTION_KEY="B_1_4_16_32_full_transition" ;;
  *) echo "SHORT_TRANSITION must be 0 or 1." >&2; exit 1 ;;
esac

if [[ "$MODE" != "pilot" && "$MODE" != "full" ]]; then
  echo "MODE must be pilot or full." >&2
  exit 1
fi

cd "$REPO_ROOT"
bash scripts/prepare_runpod_asap_prefetch_runtime.sh
mkdir -p "$OUTPUT_BASE" "$HF_HOME"

common_env=(
  RUN_ENVIRONMENT=runpod
  VIRTUAL_ENV="$VENV_ROOT"
  PATH="$VENV_ROOT/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
  PYTHONPATH="$REPO_ROOT:/opt/sglang/python:/opt/lmcache"
  LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu"
  HF_HOME="$HF_HOME"
  WORKSPACE_ROOT="$REPO_ROOT"
  OUTPUT_BASE="$OUTPUT_BASE"
  MAX_FULL_SECONDS="$MAX_FULL_SECONDS"
  FULL_PROJECTION_KEY="$FULL_PROJECTION_KEY"
)

if [[ "$MODE" == "full" ]]; then
  if [[ -z "${PILOT_VALIDATION_PATH:-}" ]]; then
    echo "Full mode requires PILOT_VALIDATION_PATH from the matched two-system pilot." >&2
    exit 1
  fi
  "$VENV_ROOT/bin/python" - "$PILOT_VALIDATION_PATH" "$MAX_FULL_SECONDS" "$FULL_PROJECTION_KEY" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
maximum_seconds = float(sys.argv[2])
projection_key = sys.argv[3]
if not report.get("valid"):
    raise SystemExit("pilot validation did not pass")
if report.get("comparison_contract") != "hicache_residency_pair.v2":
    raise SystemExit("pilot predates the matched HiCache residency contract")
if report.get("servers") != ["hbm_oracle", "instrumented_sglang_hicache"]:
    raise SystemExit("pilot must contain exactly HBM Oracle and SGLang HiCache")
if report.get("full_projection_profile") not in (
    "B_1_4_16_32_short_transition", "B_1_4_16_32_full_transition"
):
    raise SystemExit("pilot did not validate the expanded B={1,4,16,32} profile")
if report.get("batch_sizes") != [1, 4, 16, 32]:
    raise SystemExit("pilot must exercise all four batch sizes")
projection = report.get("full_projection_seconds_by_batch_panel", {}).get(
    projection_key, float("inf")
)
if projection > maximum_seconds:
    raise SystemExit(
        f"pilot projects {projection:.1f}s, above the {maximum_seconds:.1f}s limit"
    )
PY
fi

echo "Starting RunPod matched headroom $MODE: HBM Oracle and SGLang HiCache."
study_command=(env "${common_env[@]}" \
  MODE="$MODE" \
  RUN_ID="$RUN_ID" \
  BATCH_SIZES='1 4 16 32' \
  SHORT_TRANSITION="$SHORT_TRANSITION" \
  FOUR_HOUR_PROFILE=0 \
  bash scripts/execute_asap_prefetch_study_on_allocated_vista.sh)
if [[ "$MODE" == "full" ]]; then
  timeout --signal=TERM --kill-after=60s "$MAX_FULL_SECONDS" "${study_command[@]}"
else
  "${study_command[@]}"
fi

echo "RunPod headroom $MODE complete: $OUTPUT_BASE/${RUN_ID}__asap_prefetch_${MODE}"
