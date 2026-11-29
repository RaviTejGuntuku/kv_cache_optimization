#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN="${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-1}"

log_progress() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

# This script never requests hardware. Run it manually inside an Apptainer
# container on a Vista GH node that the user has already allocated.

if [[ -z "${SLURM_JOB_ID:-}" && "${HEADROOM_ALLOW_RUNPOD:-0}" != "1" ]]; then
  echo "No Slurm allocation detected. Set HEADROOM_ALLOW_RUNPOD=1 only on an authorized RunPod session." >&2
  exit 1
fi

MODE="${MODE:-pilot}"
STUDY="${STUDY:-both}"
BASE_UNIT="${BASE_UNIT:-256}"
OUTPUT_BASE="${OUTPUT_BASE:-/scratch/headroom_results}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
H1_PILOT_REPETITIONS="${H1_PILOT_REPETITIONS:-2}"
H2_PILOT_COMPUTE_SAMPLES="${H2_PILOT_COMPUTE_SAMPLES:-3}"
H2_PILOT_COMPUTE_WARMUPS="${H2_PILOT_COMPUTE_WARMUPS:-1}"
H2_PILOT_DMA_REPETITIONS="${H2_PILOT_DMA_REPETITIONS:-2}"
H2_PILOT_DMA_WARMUPS="${H2_PILOT_DMA_WARMUPS:-1}"
H2_PILOT_K="${H2_PILOT_K:-1,1024,32768}"
H2_FULL_COMPUTE_SAMPLES="${H2_FULL_COMPUTE_SAMPLES:-100}"
H2_FULL_COMPUTE_WARMUPS="${H2_FULL_COMPUTE_WARMUPS:-10}"
H2_FULL_DMA_REPETITIONS="${H2_FULL_DMA_REPETITIONS:-20}"
H2_FULL_DMA_WARMUPS="${H2_FULL_DMA_WARMUPS:-5}"
H1_BATCHES="${H1_BATCHES:-}"
SKIP_H1_CAPACITY_PROBE="${SKIP_H1_CAPACITY_PROBE:-0}"

if [[ "$MODE" != "pilot" && "$MODE" != "full" ]]; then
  echo "MODE must be pilot or full" >&2
  exit 1
fi
if [[ "$STUDY" != "1" && "$STUDY" != "2" && "$STUDY" != "both" ]]; then
  echo "STUDY must be 1, 2, or both" >&2
  exit 1
fi
if [[ -z "${HF_HOME:-}" ]]; then
  echo "HF_HOME must point to a writable cache mounted inside the container" >&2
  exit 1
fi
mkdir -p "$HF_HOME" "$OUTPUT_BASE"
if [[ ! -w "$HF_HOME" || ! -w "$OUTPUT_BASE" ]]; then
  echo "HF_HOME and OUTPUT_BASE must be writable inside the container" >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is unavailable; invoke the container with apptainer exec --nv" >&2
  exit 1
fi
if [[ "$MODE" == "pilot" && ( "$STUDY" == "2" || "$STUDY" == "both" ) ]] \
  && ! command -v nsys >/dev/null 2>&1; then
  echo "nsys is required for the two Headroom 2 pilot overlap traces" >&2
  exit 1
fi

cd "$WORKSPACE_ROOT"
log_progress "Starting Headroom studies: mode=$MODE study=$STUDY base_unit=$BASE_UNIT run_id=$RUN_ID"
log_progress "Long-context override: VLLM_ALLOW_LONG_MAX_MODEL_LEN=$VLLM_ALLOW_LONG_MAX_MODEL_LEN"
log_progress "Checking the container runtime contract"
python benchmarking/setup/check_headroom_runtime_contract.py
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
log_progress "Runtime contract passed"

if [[ "$STUDY" == "1" || "$STUDY" == "both" ]]; then
  if [[ "$MODE" == "pilot" ]]; then
    BATCHES=(1 4)
    H1_ARGS=(--pilot --repetitions "$H1_PILOT_REPETITIONS")
  else
    BATCHES=(1 4 8 16 32)
    H1_ARGS=(--base-unit "$BASE_UNIT")
  fi
  if [[ -n "$H1_BATCHES" ]]; then
    read -r -a BATCHES <<< "${H1_BATCHES//,/ }"
  fi
  if (( ${#BATCHES[@]} == 0 )); then
    echo "H1_BATCHES must select at least one batch" >&2
    exit 1
  fi
  for batch_size in "${BATCHES[@]}"; do
    if [[ "$MODE" == "pilot" && "$batch_size" != "1" && "$batch_size" != "4" ]]; then
      echo "Pilot H1_BATCHES entries must be 1 or 4" >&2
      exit 1
    fi
    if [[ "$MODE" == "full" && ! " 1 4 8 16 32 " =~ " $batch_size " ]]; then
      echo "Full H1_BATCHES entries must be one of 1,4,8,16,32" >&2
      exit 1
    fi
  done
  H1_ROOT="$OUTPUT_BASE/${RUN_ID}__headroom_1_${MODE}"
  mkdir -p "$H1_ROOT"
  if [[ "$SKIP_H1_CAPACITY_PROBE" != "1" ]]; then
    log_progress "Headroom 1 capacity probe started"
    python benchmarking/runners/probe_headroom_1_capacity.py \
      --output-root "$H1_ROOT/capacity_probe" \
      --base-unit "$BASE_UNIT"
    log_progress "Headroom 1 capacity probe completed"
  else
    log_progress "Headroom 1 capacity probe skipped for resumed run"
  fi
  for batch_size in "${BATCHES[@]}"; do
    for condition in lmcache hbm_oracle; do
      log_progress "Headroom 1 started: condition=$condition batch_size=$batch_size"
      python benchmarking/runners/run_headroom_1.py \
        --output-root "$H1_ROOT/${condition}_b${batch_size}" \
        --condition "$condition" \
        --batch-size "$batch_size" \
        "${H1_ARGS[@]}"
      log_progress "Headroom 1 completed: condition=$condition batch_size=$batch_size"
    done
    log_progress "Headroom 1 paired validation started: batch_size=$batch_size"
    python benchmarking/setup/validate_headroom_1_pair.py \
      --lmcache-dir "$H1_ROOT/lmcache_b${batch_size}" \
      --oracle-dir "$H1_ROOT/hbm_oracle_b${batch_size}" \
      --output "$H1_ROOT/cross_condition_b${batch_size}.json"
    log_progress "Headroom 1 paired validation passed: batch_size=$batch_size"
  done
  log_progress "Finalizing Headroom 1 artifacts"
  python benchmarking/setup/finalize_headroom_results.py "$H1_ROOT"
  log_progress "Headroom 1 GPU artifacts complete: $H1_ROOT"
fi

if [[ "$STUDY" == "2" || "$STUDY" == "both" ]]; then
  H2_ROOT="$OUTPUT_BASE/${RUN_ID}__headroom_2_${MODE}"
  if [[ "$MODE" == "pilot" ]]; then
    H2_ARGS=(
      --pilot
      --compute-samples "$H2_PILOT_COMPUTE_SAMPLES"
      --compute-warmups "$H2_PILOT_COMPUTE_WARMUPS"
      --dma-repetitions "$H2_PILOT_DMA_REPETITIONS"
      --dma-warmups "$H2_PILOT_DMA_WARMUPS"
      --k "$H2_PILOT_K"
    )
  else
    if (( BASE_UNIT % 16 != 0 )); then
      echo "BASE_UNIT must be divisible by 16" >&2
      exit 1
    fi
    H2_REUSABLE_BLOCKS=$((54 * BASE_UNIT / 16))
    H2_ARGS=(
      --batch-size 1
      --reusable-blocks-per-conversation "$H2_REUSABLE_BLOCKS"
      --compute-samples "$H2_FULL_COMPUTE_SAMPLES"
      --compute-warmups "$H2_FULL_COMPUTE_WARMUPS"
      --dma-repetitions "$H2_FULL_DMA_REPETITIONS"
      --dma-warmups "$H2_FULL_DMA_WARMUPS"
    )
    log_progress "Headroom 2 five-hour profile: compute=${H2_FULL_COMPUTE_SAMPLES}+${H2_FULL_COMPUTE_WARMUPS} warmup DMA=${H2_FULL_DMA_REPETITIONS}+${H2_FULL_DMA_WARMUPS} warmup per K/direction"
  fi
  log_progress "Headroom 2 measurement started"
  python benchmarking/runners/run_headroom_2.py \
    --output-root "$H2_ROOT" \
    "${H2_ARGS[@]}"
  log_progress "Headroom 2 measurement completed"
  if [[ "$MODE" == "pilot" ]]; then
    mkdir -p "$H2_ROOT/traces" "$H2_ROOT/trace_runs"
    for direction in h2d d2h; do
      log_progress "Headroom 2 Nsight trace started: direction=$direction k=1024"
      nsys profile \
        --force-overwrite=true \
        --trace=cuda,nvtx,osrt \
        --output="$H2_ROOT/traces/model_active_${direction}_k1024" \
        python benchmarking/runners/run_headroom_2.py \
          --output-root "$H2_ROOT/trace_runs/$direction" \
          --pilot \
          --k 1024 \
          --directions "$direction" \
          --compute-samples 1 \
          --compute-warmups 0 \
          --dma-repetitions 1 \
          --dma-warmups 0
      log_progress "Headroom 2 Nsight trace completed: direction=$direction k=1024"
    done
  fi
  log_progress "Finalizing Headroom 2 artifacts"
  python benchmarking/setup/finalize_headroom_results.py "$H2_ROOT"
  log_progress "Headroom 2 GPU artifacts complete: $H2_ROOT"
fi

log_progress "GPU work is complete. Pull raw result directories to the local host before analysis and plotting."
