#!/usr/bin/env bash
set -Eeuo pipefail

export PYTHONUNBUFFERED=1
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++

log_progress() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

RUN_ENVIRONMENT="${RUN_ENVIRONMENT:-$([[ -n "${SLURM_JOB_ID:-}" ]] && echo vista || echo runpod)}"
if [[ "$RUN_ENVIRONMENT" != "vista" && "$RUN_ENVIRONMENT" != "runpod" ]]; then
  echo "RUN_ENVIRONMENT must be vista or runpod." >&2
  exit 1
fi
if [[ "$RUN_ENVIRONMENT" == "vista" && -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Vista execution requires a user-submitted Slurm job." >&2
  exit 1
fi
export RUN_ENVIRONMENT
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  echo "Activate the ASAP study virtual environment before running." >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is unavailable; invoke Apptainer with --nv." >&2
  exit 1
fi
if ! command -v timeout >/dev/null 2>&1; then
  echo "GNU timeout is required for the hard measurement deadline." >&2
  exit 1
fi

MODE="${MODE:-pilot}"
if [[ "$MODE" != "pilot" && "$MODE" != "full" ]]; then
  echo "MODE must be pilot or full." >&2
  exit 1
fi

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
OUTPUT_BASE="${OUTPUT_BASE:-${SCRATCH:-/workspace}/headroom_results}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
MAX_CONTEXT="${MAX_CONTEXT:-32768}"
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-524288}"
MAX_BATCH_PREFILL_TOKENS="${MAX_BATCH_PREFILL_TOKENS:-131072}"
HOST_CACHE_GB="${HOST_CACHE_GB:-80}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.72}"
PORT="${PORT:-30000}"
MAX_MEASUREMENT_SECONDS="${MAX_MEASUREMENT_SECONDS:-6000}"
FULL_BUDGET_SECONDS="${FULL_BUDGET_SECONDS:-6000}"
CALIBRATION_K_VALUES="${CALIBRATION_K_VALUES:-1,4,8,16,32}"
EVALUATION_BATCH_SIZES="${EVALUATION_BATCH_SIZES:-1 16 32}"
EVALUATION_K_VALUES="${EVALUATION_K_VALUES:-}"
OUTPUT_ROOT="$OUTPUT_BASE/${RUN_ID}__jit_prefetch_${MODE}"
CALIBRATION_ROOT="$OUTPUT_ROOT/calibration"
EVALUATION_ROOT="$OUTPUT_ROOT/evaluation/raw"
STUDY_START_SECONDS=$SECONDS
STUDY_STATUS="running"
SERVER_PID=""

mkdir -p "$CALIBRATION_ROOT/raw" "$EVALUATION_ROOT" "$HF_HOME"
cd "$WORKSPACE_ROOT"

JIT_PATCH="$WORKSPACE_ROOT/containers/patches/sglang_jit_prefetch.patch"
SGLANG_OVERLAY_ID="${SLURM_JOB_ID:-runpod-$RUN_ID}"
SGLANG_OVERLAY_PARENT="${SCRATCH:-/workspace}/jit_sglang_overlays/$SGLANG_OVERLAY_ID"
if [[ ! -r "$JIT_PATCH" ]]; then
  echo "Pinned JIT SGLang patch is missing: $JIT_PATCH" >&2
  exit 1
fi
if ! command -v patch >/dev/null 2>&1; then
  echo "The pinned container does not provide the patch utility." >&2
  exit 1
fi
mkdir -p "$SGLANG_OVERLAY_PARENT"
cp -a /opt/sglang/python/sglang "$SGLANG_OVERLAY_PARENT/"
(
  cd "$SGLANG_OVERLAY_PARENT"
  patch --batch --forward -p2 < "$JIT_PATCH"
)
export PYTHONPATH="$SGLANG_OVERLAY_PARENT:$WORKSPACE_ROOT:/opt/sglang/python"
log_progress "Applied pinned JIT SGLang overlay: $JIT_PATCH"

write_study_manifest() {
  python - "$OUTPUT_ROOT/run_manifest.json" "$STUDY_STATUS" "$MODE" \
    "$RUN_ID" "$MAX_MEASUREMENT_SECONDS" "$EVALUATION_BATCH_SIZES" <<'PY'
import json
import os
import sys
from pathlib import Path

path, status, mode, run_id, deadline, evaluation_batch_sizes = sys.argv[1:]
payload = {
    "schema_version": "jit_prefetch_study.v1",
    "status": status,
    "mode": mode,
    "run_id": run_id,
    "systems": [
        "hbm_oracle",
        "instrumented_sglang_hicache",
        "jit_sglang_hicache",
    ],
    "batch_sizes": [int(value) for value in evaluation_batch_sizes.split()],
    "transition_batch_sizes": (
        [16] if "16" in evaluation_batch_sizes.split() else []
    ),
    "max_measurement_seconds": int(deadline),
    "run_environment": os.environ.get("RUN_ENVIRONMENT", "unknown"),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
}
Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY
}

stop_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}

finalize_on_exit() {
  local status=$?
  stop_server
  if [[ "$STUDY_STATUS" != "complete" ]]; then
    STUDY_STATUS="incomplete"
    write_study_manifest || true
  fi
  if [[ -d "$OUTPUT_ROOT" ]]; then
    python benchmarking/setup/finalize_headroom_results.py "$OUTPUT_ROOT" || true
  fi
  exit "$status"
}
trap finalize_on_exit EXIT
trap 'exit 130' INT TERM

remaining_seconds() {
  printf '%s' "$((MAX_MEASUREMENT_SECONDS - (SECONDS - STUDY_START_SECONDS)))"
}

run_bounded() {
  local remaining
  remaining="$(remaining_seconds)"
  if (( remaining <= 0 )); then
    echo "Hard JIT measurement deadline reached before: $*" >&2
    return 124
  fi
  timeout --signal=TERM --kill-after=30s "${remaining}s" "$@"
}

wait_for_server() {
  local attempts=0
  until curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null; do
    attempts=$((attempts + 1))
    if [[ "$attempts" -ge 180 ]]; then
      echo "SGLang server failed to become healthy." >&2
      return 1
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "SGLang server exited during startup." >&2
      return 1
    fi
    sleep 2
  done
}

wait_for_gpu_release() {
  local attempts=0
  local used_mib
  while true; do
    used_mib="$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits \
      | awk '{sum += $1} END {print sum + 0}')"
    if [[ "$used_mib" -lt 1024 ]]; then
      return 0
    fi
    attempts=$((attempts + 1))
    if [[ "$attempts" -ge 60 ]]; then
      echo "GPU memory did not return below 1 GiB after server shutdown." >&2
      return 1
    fi
    sleep 2
  done
}

start_server() {
  local server=$1
  local batch_size=$2
  local server_dir=$3
  mkdir -p "$server_dir"
  export SGLANG_ASAP_TRACE_PATH="$server_dir/server_events.jsonl"
  export SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP=0
  unset LMCACHE_CONFIG_FILE LMCACHE_USE_EXPERIMENTAL
  unset SGLANG_JIT_PREFETCH_ENABLED SGLANG_JIT_PREFETCH_PROFILE
  unset SGLANG_JIT_PREFETCH_BATCH_BLOCKS SGLANG_JIT_PREFETCH_RESERVE_BLOCKS
  unset SGLANG_JIT_PREFETCH_FLUSH_INTERVAL_MS

  local server_args=(
    --model-path "$MODEL_PATH"
    --host 127.0.0.1
    --port "$PORT"
    --page-size 16
    --schedule-policy fcfs
    --random-seed 0
    --decode-attention-backend flashinfer
    --max-running-requests "$batch_size"
    --radix-eviction-policy lru
    --mem-fraction-static "$MEM_FRACTION_STATIC"
    --context-length "$MAX_CONTEXT"
    --chunked-prefill-size "$MAX_PREFILL_TOKENS"
    --max-prefill-tokens "$MAX_PREFILL_TOKENS"
    --disable-piecewise-cuda-graph
  )
  if [[ "$server" != "hbm_oracle" ]]; then
    server_args+=(
      --enable-hierarchical-cache
      --hicache-size "$HOST_CACHE_GB"
      --hicache-write-policy write_through
      --hicache-io-backend kernel
      --hicache-mem-layout layer_first
    )
  fi
  if [[ "$server" == "jit_sglang_hicache" ]]; then
    export SGLANG_JIT_PREFETCH_ENABLED=1
    export SGLANG_JIT_PREFETCH_PROFILE="$CALIBRATION_ROOT/jit_profile.json"
    export SGLANG_JIT_PREFETCH_BATCH_BLOCKS="$JIT_BATCH_BLOCKS"
    export SGLANG_JIT_PREFETCH_RESERVE_BLOCKS="$JIT_RESERVE_BLOCKS"
    export SGLANG_JIT_PREFETCH_FLUSH_INTERVAL_MS=1.0
  fi

  local remaining
  remaining="$(remaining_seconds)"
  if (( remaining <= 0 )); then
    echo "Hard JIT measurement deadline reached before server startup." >&2
    return 124
  fi
  timeout --signal=TERM --kill-after=30s "${remaining}s" \
    python -m sglang.launch_server "${server_args[@]}" \
    >"$server_dir/server.log" 2>&1 &
  SERVER_PID=$!
  wait_for_server
}

write_study_manifest
log_progress "Validating Vista GPU runtime"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv
run_bounded python benchmarking/setup/validate_asap_prefetch_runtime.py \
  | tee "$OUTPUT_ROOT/runtime_validation.json"

log_progress "Calibration: stock HiCache compute and transfer profile"
CALIBRATION_TRACE_ROOT="$CALIBRATION_ROOT/raw/instrumented_sglang_hicache__b32"
start_server instrumented_sglang_hicache 32 "$CALIBRATION_TRACE_ROOT"
for batch_size in 1 16 32; do
  run_dir="$CALIBRATION_TRACE_ROOT/calibration_b${batch_size}"
  log_progress "Calibration B=$batch_size K=$CALIBRATION_K_VALUES"
  run_bounded python benchmarking/runners/run_asap_prefetch_study.py \
    --server instrumented_sglang_hicache \
    --sweep monotonic \
    --batch-size "$batch_size" \
    --k-values "$CALIBRATION_K_VALUES" \
    --allow-page-granular-k \
    --maximum-k 32 \
    --repetitions 1 \
    --warmups 1 \
    --group-size 2 \
    --preparation-cohort-size 2 \
    --host-cache-gb "$HOST_CACHE_GB" \
    --demotion-method device_evict \
    --max-context "$MAX_CONTEXT" \
    --max-batch-prefill-tokens "$MAX_BATCH_PREFILL_TOKENS" \
    --base-url "http://127.0.0.1:${PORT}" \
    --output "$run_dir"
done
stop_server
wait_for_gpu_release

log_progress "Fitting held-out JIT duration profile"
run_bounded python -m benchmarking.jit_prefetch.build_calibration_profile \
  "$CALIBRATION_ROOT/raw" "$CALIBRATION_ROOT"
read -r JIT_BATCH_BLOCKS JIT_RESERVE_BLOCKS < <(
  python - "$CALIBRATION_ROOT/runtime_config.json" <<'PY'
import json
import sys
config = json.load(open(sys.argv[1]))
print(config["batch_blocks"], config["reserve_blocks"])
PY
)
log_progress "Selected JIT batch=$JIT_BATCH_BLOCKS blocks reserve=$JIT_RESERVE_BLOCKS blocks"

if [[ "$MODE" == "pilot" ]]; then
  REPETITIONS=1
else
  REPETITIONS=3
fi
WARMUPS=1
SERVERS=(hbm_oracle instrumented_sglang_hicache jit_sglang_hicache)
read -r -a BATCH_SIZES <<< "$EVALUATION_BATCH_SIZES"

batch_index=0
for batch_size in "${BATCH_SIZES[@]}"; do
  rotation=$((batch_index % ${#SERVERS[@]}))
  batch_index=$((batch_index + 1))
  order=("${SERVERS[@]:rotation}" "${SERVERS[@]:0:rotation}")
  for server in "${order[@]}"; do
    server_dir="$EVALUATION_ROOT/${server}__b${batch_size}"
    log_progress "Evaluation server=$server B=$batch_size repetitions=$REPETITIONS"
    start_server "$server" "$batch_size" "$server_dir"
    sweeps=(monotonic)
    if [[ "$batch_size" == "16" ]]; then
      sweeps+=(big_small_big)
    fi
    for sweep in "${sweeps[@]}"; do
      run_dir="$server_dir/$sweep"
      log_progress "Measuring server=$server B=$batch_size workload=$sweep"
      profile_args=(--jit-two-hour-profile)
      if [[ -n "$EVALUATION_K_VALUES" ]]; then
        profile_args=(
          --k-values "$EVALUATION_K_VALUES"
          --allow-page-granular-k
          --maximum-k "$EVALUATION_K_VALUES"
        )
      fi
      run_bounded python benchmarking/runners/run_asap_prefetch_study.py \
        --server "$server" \
        --sweep "$sweep" \
        --batch-size "$batch_size" \
        "${profile_args[@]}" \
        --repetitions "$REPETITIONS" \
        --warmups "$WARMUPS" \
        --group-size 2 \
        --preparation-cohort-size 2 \
        --host-cache-gb "$HOST_CACHE_GB" \
        --demotion-method device_evict \
        --max-context "$MAX_CONTEXT" \
        --max-batch-prefill-tokens "$MAX_BATCH_PREFILL_TOKENS" \
        --base-url "http://127.0.0.1:${PORT}" \
        --output "$run_dir"
    done
    stop_server
    wait_for_gpu_release
  done
done

log_progress "Validating paired outputs, actual recomputation, safety, and runtime"
VALIDATION_BUDGET="$MAX_MEASUREMENT_SECONDS"
if [[ "$MODE" == "pilot" ]]; then
  VALIDATION_BUDGET="$FULL_BUDGET_SECONDS"
fi
run_bounded python benchmarking/setup/validate_jit_prefetch_results.py \
  "$OUTPUT_ROOT" \
  --mode "$MODE" \
  --observed-wall-seconds "$((SECONDS - STUDY_START_SECONDS))" \
  --max-measurement-seconds "$VALIDATION_BUDGET"

if [[ -n "${PIPELINE_RUN_SPEC:-}" ]]; then
  cp "$PIPELINE_RUN_SPEC" "$OUTPUT_ROOT/pipeline_run_spec.json"
fi
STUDY_STATUS="complete"
write_study_manifest
python benchmarking/setup/finalize_headroom_results.py "$OUTPUT_ROOT"
log_progress "JIT prefetch $MODE complete: $OUTPUT_ROOT"
log_progress "Sync this raw directory to the Mac before analysis"
