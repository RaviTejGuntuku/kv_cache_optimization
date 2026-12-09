#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
STUDY_START_SECONDS=$SECONDS

log_progress() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

if [[ ! -x "$CC" || ! -x "$CXX" ]]; then
  echo "Pinned container compilers are unavailable: CC=$CC CXX=$CXX" >&2
  exit 1
fi
log_progress "Using container compilers: CC=$CC CXX=$CXX"

RUN_ENVIRONMENT="${RUN_ENVIRONMENT:-$([[ -n "${SLURM_JOB_ID:-}" ]] && echo vista || echo runpod)}"
if [[ "$RUN_ENVIRONMENT" != "vista" && "$RUN_ENVIRONMENT" != "runpod" ]]; then
  echo "RUN_ENVIRONMENT must be vista or runpod." >&2
  exit 1
fi
if [[ "$RUN_ENVIRONMENT" == "vista" && -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Vista execution requires a user-submitted Slurm allocation." >&2
  exit 1
fi
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  echo "Activate the ASAP study virtual environment before running." >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is unavailable; invoke Apptainer with --nv." >&2
  exit 1
fi

MODE="${MODE:-pilot}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
OUTPUT_BASE="${OUTPUT_BASE:-${SCRATCH:-/workspace}/asap_prefetch_results}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
MAX_CONTEXT="${MAX_CONTEXT:-32768}"
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-524288}"
MAX_BATCH_PREFILL_TOKENS="${MAX_BATCH_PREFILL_TOKENS:-131072}"
HOST_CACHE_GB="${HOST_CACHE_GB:-80}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.72}"
PORT="${PORT:-30000}"
MAX_FULL_SECONDS="${MAX_FULL_SECONDS:-12600}"
FULL_PROJECTION_KEY="${FULL_PROJECTION_KEY:-B_1_4_16_32_full_transition}"
DEMOTION_METHOD="${DEMOTION_METHOD:-device_evict}"
SHORT_TRANSITION="${SHORT_TRANSITION:-0}"
FOUR_HOUR_PROFILE="${FOUR_HOUR_PROFILE:-0}"

if [[ "$MODE" != "pilot" && "$MODE" != "full" && "$MODE" != "diagnostic" ]]; then
  echo "MODE must be pilot, diagnostic, or full." >&2
  exit 1
fi
if [[ "$HOST_CACHE_GB" != "80" ]]; then
  echo "HOST_CACHE_GB must remain 80 for both matched HiCache configurations." >&2
  exit 1
fi

if [[ "$MODE" == "pilot" ]]; then
  read -r -a BATCH_SIZES <<< "${BATCH_SIZES:-1 4 16 32}"
  REPETITIONS="${REPETITIONS:-5}"
  WARMUPS="${WARMUPS:-1}"
  PREPARATION_COHORT_SIZE="${PREPARATION_COHORT_SIZE:-2}"
  read -r -a SWEEPS <<< "${SWEEPS:-monotonic big_small_big}"
elif [[ "$MODE" == "diagnostic" ]]; then
  read -r -a BATCH_SIZES <<< "${BATCH_SIZES:-1}"
  REPETITIONS="${REPETITIONS:-5}"
  WARMUPS="${WARMUPS:-1}"
  PREPARATION_COHORT_SIZE="${PREPARATION_COHORT_SIZE:-2}"
  read -r -a SWEEPS <<< "${SWEEPS:-big_small_big}"
else
  read -r -a BATCH_SIZES <<< "${BATCH_SIZES:-1 4 16 32}"
  REPETITIONS="${REPETITIONS:-10}"
  WARMUPS="${WARMUPS:-2}"
  PREPARATION_COHORT_SIZE="${PREPARATION_COHORT_SIZE:-2}"
  read -r -a SWEEPS <<< "${SWEEPS:-monotonic big_small_big}"
fi
read -r -a SERVERS <<< "${SERVER_SELECTION:-hbm_oracle instrumented_sglang_hicache}"
for server in "${SERVERS[@]}"; do
  case "$server" in
    hbm_oracle|instrumented_sglang_hicache) ;;
    *) echo "Unknown server selection: $server" >&2; exit 1 ;;
  esac
done
if [[ "$MODE" != "diagnostic" && " ${SERVERS[*]} " != " hbm_oracle instrumented_sglang_hicache " ]]; then
  echo "Pilot/full modes require exactly the matched Oracle and HiCache pair." >&2
  exit 1
fi
OUTPUT_ROOT="$OUTPUT_BASE/${RUN_ID}__asap_prefetch_${MODE}"
RAW_ROOT="$OUTPUT_ROOT/raw"
mkdir -p "$RAW_ROOT" "$HF_HOME"
cd "$WORKSPACE_ROOT"

SERVER_PID=""
stop_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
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
trap stop_server EXIT INT TERM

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

log_progress "Validating $RUN_ENVIRONMENT GPU runtime"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv
python benchmarking/setup/validate_asap_prefetch_runtime.py \
  | tee "$OUTPUT_ROOT/runtime_validation.json"

run_index=0
batch_index=0
for batch_size in "${BATCH_SIZES[@]}"; do
  # B={1,4,16} are all congruent modulo three, so rotating by the numeric
  # batch size silently produced the same server order for every panel.
  rotation=$((batch_index % ${#SERVERS[@]}))
  batch_index=$((batch_index + 1))
  ORDER=("${SERVERS[@]:rotation}" "${SERVERS[@]:0:rotation}")
  for server in "${ORDER[@]}"; do
      run_index=$((run_index + 1))
      SERVER_DIR="$RAW_ROOT/${server}__b${batch_size}"
      mkdir -p "$SERVER_DIR"
      export SGLANG_ASAP_TRACE_PATH="$SERVER_DIR/server_events.jsonl"
      export SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP=0
      export ASAP_COMPARISON_CONTRACT=hicache_residency_pair.v2
      unset LMCACHE_CONFIG_FILE LMCACHE_USE_EXPERIMENTAL
      log_progress "Server run $run_index: server=$server B=$batch_size workloads=${SWEEPS[*]}"

      SERVER_ARGS=(
        --model-path "$MODEL_PATH" \
        --host 127.0.0.1 \
        --port "$PORT" \
        --page-size 16 \
        --schedule-policy fcfs \
        --random-seed 0 \
        --dtype bfloat16 \
        --kv-cache-dtype auto \
        --attention-backend fa3 \
        --prefill-attention-backend fa3 \
        --decode-attention-backend flashinfer \
        --max-running-requests "$batch_size" \
        --radix-eviction-policy lru \
        --mem-fraction-static "$MEM_FRACTION_STATIC" \
        --context-length "$MAX_CONTEXT" \
        --chunked-prefill-size "$MAX_PREFILL_TOKENS" \
        --max-prefill-tokens "$MAX_PREFILL_TOKENS" \
        --disable-piecewise-cuda-graph
      )
      # Identical cache/controller/write-back path in both arms. Only the
      # runner's untimed device eviction distinguishes host from HBM residency.
      SERVER_ARGS+=(
        --enable-hierarchical-cache
        --hicache-size "$HOST_CACHE_GB"
        --hicache-write-policy write_through
        --hicache-io-backend kernel
        --hicache-mem-layout layer_first
      )

      python -m sglang.launch_server "${SERVER_ARGS[@]}" \
        >"$SERVER_DIR/server.log" 2>&1 &
      SERVER_PID=$!
      wait_for_server

      for sweep in "${SWEEPS[@]}"; do
        RUN_DIR="$SERVER_DIR/$sweep"
        mkdir -p "$RUN_DIR"
        log_progress "Measuring server=$server workload=$sweep B=$batch_size"
        RUNNER_ARGS=(
          --server "$server"
          --sweep "$sweep"
          --batch-size "$batch_size"
          --max-context "$MAX_CONTEXT"
          --max-batch-prefill-tokens "$MAX_BATCH_PREFILL_TOKENS"
          --repetitions "$REPETITIONS"
          --warmups "$WARMUPS"
          --group-size 2
          --preparation-cohort-size "$PREPARATION_COHORT_SIZE"
          --host-cache-gb "$HOST_CACHE_GB"
          --demotion-method "$DEMOTION_METHOD"
          --base-url "http://127.0.0.1:${PORT}"
          --output "$RUN_DIR"
        )
        if [[ -n "${K_VALUES:-}" ]]; then
          RUNNER_ARGS+=(--k-values "$K_VALUES")
        fi
        if [[ "$MODE" == "pilot" || "$MODE" == "diagnostic" ]]; then
          RUNNER_ARGS+=(--pilot)
        fi
        if [[ "$FOUR_HOUR_PROFILE" == "1" ]]; then
          RUNNER_ARGS+=(--four-hour-profile)
        fi
        if [[ "$SHORT_TRANSITION" == "1" && "$sweep" == "big_small_big" ]]; then
          RUNNER_ARGS+=(--short-transition)
        fi
        python benchmarking/runners/run_asap_prefetch_study.py "${RUNNER_ARGS[@]}"
      done
      log_progress "Draining writes and closing trace before server shutdown"
      python -c 'import json,sys; from benchmarking.runners.run_asap_prefetch_study import evict_device_cache; evict_device_cache(sys.argv[1],120,retain_device=True,finalize_trace=True); print(json.dumps({"success": True}))' \
        "http://127.0.0.1:${PORT}" \
        > "$SERVER_DIR/trace_finalization.json"
      stop_server
      wait_for_gpu_release
      log_progress "Completed server=$server B=$batch_size"
  done
done

log_progress "Running GPU-side invariant validation"
VALIDATOR_ARGS=(
  "$OUTPUT_ROOT"
  --max-full-seconds "$MAX_FULL_SECONDS"
  --projection-key "$FULL_PROJECTION_KEY"
  --observed-wall-seconds "$((SECONDS - STUDY_START_SECONDS))"
)
if [[ "$MODE" == "diagnostic" ]]; then
  VALIDATOR_ARGS+=(--skip-full-projection)
fi
python benchmarking/setup/validate_asap_prefetch_results.py "${VALIDATOR_ARGS[@]}"
log_progress "Finalizing raw artifacts"
if [[ -n "${PIPELINE_RUN_SPEC:-}" ]]; then
  if [[ ! -f "$PIPELINE_RUN_SPEC" ]]; then
    echo "PIPELINE_RUN_SPEC does not exist: $PIPELINE_RUN_SPEC" >&2
    exit 1
  fi
  cp "$PIPELINE_RUN_SPEC" "$OUTPUT_ROOT/pipeline_run_spec.json"
fi
python benchmarking/setup/finalize_headroom_results.py "$OUTPUT_ROOT"
log_progress "ASAP prefetch $MODE complete: $OUTPUT_ROOT"
log_progress "Sync this raw directory to the Mac; generate figures only after verification"
