#!/usr/bin/env bash
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Requires Vista GPU allocation'; exit 1; }
[[ "${PHASE:?}" == pilot || "$PHASE" == full ]] || exit 2
[[ "${RUN_NAME:?}" =~ ^[0-9]{8}T[0-9]{6}Z__schema_continuations_(pilot|full)$ ]] || exit 2
REPO_ROOT="$SCRATCH/kv_cache_research"
IMAGE="$SCRATCH/containers/kv-cache-research_vista-cu128.sif"
REQ=experiments/specs/structured_generation_headroom/requirements-smoke.txt
REQ_HASH="$(sha256sum "$REPO_ROOT/$REQ" | cut -c 1-12)"
DEP_HOST="$SCRATCH/structured-generation-deps-$REQ_HASH"
SOURCE_NAME=20261112T203524Z__structured_generation_headroom_full
OUT_HOST="$SCRATCH/headroom_results/$RUN_NAME"
test -f "$IMAGE"
test -f "$DEP_HOST/.installed"
set +u
module load tacc-apptainer
set -u
cd "$REPO_ROOT"
container() {
  apptainer exec --nv --bind "$REPO_ROOT:/workspace" --bind "$SCRATCH:/scratch" \
    --env "PYTHONPATH=/scratch/structured-generation-deps-$REQ_HASH:/workspace" \
    --env HF_HOME=/scratch/hf_home --env TRANSFORMERS_CACHE=/scratch/hf_home/transformers \
    --env OMP_NUM_THREADS=8 --env PYTHONUNBUFFERED=1 --env TOKENIZERS_PARALLELISM=false \
    "$IMAGE" "$@"
}
if [[ "${1:-}" == worker ]]; then
  index="${SLURM_PROCID}"
  echo "STAGE runtime_contract worker=$index host=$(hostname)"
  container bash -c 'cd /workspace && python -m benchmarking.setup.check_schema_stress_runtime'
  extra=()
  if [[ "$PHASE" == pilot ]]; then
    for attempt in aa124ceef39059fd4436d5aa 92cc5e68d9a47a92de394e39 9fe884c27934faaf331932b7; do
      extra+=(--attempt-id "$attempt")
    done
  fi
  container bash -c 'cd /workspace && exec python -m benchmarking.grammar_headroom.continue_incomplete "$@"' _ \
    --platform vista --source "/scratch/headroom_continuation_inputs/$SOURCE_NAME" \
    --output "/scratch/headroom_results/$RUN_NAME/worker-$index" \
    --timeout 300 --workers "$SLURM_NNODES" --worker-index "$index" "${extra[@]}"
  container python /workspace/benchmarking/setup/finalize_headroom_results.py "/scratch/headroom_results/$RUN_NAME/worker-$index"
  exit 0
fi
test ! -e "$OUT_HOST"
mkdir -p "$OUT_HOST"
echo "STAGE start job=$SLURM_JOB_ID phase=$PHASE nodes=$SLURM_NNODES run=$RUN_NAME"
srun --label --kill-on-bad-exit=1 --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" --ntasks-per-node=1 \
  bash scripts/execute_continuations_vista.sh worker
container python /workspace/benchmarking/setup/finalize_headroom_results.py "/scratch/headroom_results/$RUN_NAME"
echo 'STAGE complete_raw_ready_for_mac_verification'
