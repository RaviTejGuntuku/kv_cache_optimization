#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN="${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-1}"

log_progress() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run this script only inside a user-submitted Vista GPU allocation." >&2
  exit 1
fi
if [[ -z "${HF_HOME:-}" || -z "${SCRATCH:-}" ]]; then
  echo "HF_HOME and SCRATCH must be set inside the Vista container." >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is unavailable; invoke Apptainer with --nv." >&2
  exit 1
fi

MODE="${MODE:-pilot}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
OUTPUT_BASE="${OUTPUT_BASE:-$SCRATCH/headroom_results}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-49152}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
LMCACHE_CPU_GB="${LMCACHE_CPU_GB:-80}"

if [[ "$MODE" != "pilot" && "$MODE" != "full" ]]; then
  echo "MODE must be pilot or full." >&2
  exit 1
fi

OUTPUT_ROOT="$OUTPUT_BASE/${RUN_ID}__headroom_2_extension_${MODE}"
mkdir -p "$HF_HOME" "$OUTPUT_ROOT"
cd "$WORKSPACE_ROOT"

log_progress "Checking the pinned Vista runtime contract"
HEADROOM_ALLOWED_GPU_SUBSTRINGS="GH200" \
  python benchmarking/setup/check_headroom_runtime_contract.py
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,power.limit,clocks.max.sm,clocks.max.memory --format=csv

ARGS=(
  --output-root "$OUTPUT_ROOT"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --lmcache-cpu-gb "$LMCACHE_CPU_GB"
)
if [[ "$MODE" == "pilot" ]]; then
  ARGS+=(--pilot)
fi
if [[ -n "${K_VALUES:-}" ]]; then
  ARGS+=(--k "$K_VALUES")
fi

log_progress "Starting Headroom 2 extension: mode=$MODE output=$OUTPUT_ROOT"
python benchmarking/runners/run_headroom_2_extension.py "${ARGS[@]}"
log_progress "Measurement finished; finalizing raw artifacts"
if [[ -n "${PIPELINE_RUN_SPEC:-}" ]]; then
  if [[ ! -f "$PIPELINE_RUN_SPEC" ]]; then
    echo "PIPELINE_RUN_SPEC does not exist: $PIPELINE_RUN_SPEC" >&2
    exit 1
  fi
  cp "$PIPELINE_RUN_SPEC" "$OUTPUT_ROOT/pipeline_run_spec.json"
fi
python benchmarking/setup/finalize_headroom_results.py "$OUTPUT_ROOT"
log_progress "Headroom 2 extension complete: $OUTPUT_ROOT"
log_progress "Sync this raw directory to the Mac before running the analysis script"
