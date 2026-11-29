#!/usr/bin/env bash
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Requires Vista GPU allocation'; exit 1; }
[[ "${PHASE:?}" == pilot || "$PHASE" == full ]] || exit 1
[[ "${RUN_NAME:?}" =~ ^[0-9]{8}T[0-9]{6}Z__structured_generation_headroom_(pilot|full)$ ]] || exit 1
REPO_ROOT="$SCRATCH/kv_cache_research"
IMAGE="$SCRATCH/containers/kv-cache-research_vista-cu128.sif"
REQ=experiments/specs/structured_generation_headroom/requirements-smoke.txt
REQ_HASH="$(sha256sum "$REPO_ROOT/$REQ" | cut -c 1-12)"
DEP_HOST="$SCRATCH/structured-generation-deps-$REQ_HASH"
export TOTAL_WORKERS="${TOTAL_WORKERS:-$SLURM_NNODES}"
export WORKER_OFFSET="${WORKER_OFFSET:-0}"
WORK_ROOT="$SCRATCH/headroom44-workers/$RUN_NAME"
OUT_HOST="$SCRATCH/headroom_results/$RUN_NAME"
test -f "$IMAGE"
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
  index="$((SLURM_PROCID+WORKER_OFFSET))"
  echo "STAGE runtime_contract worker=$index host=$(hostname)"
  container bash -c 'cd /workspace && python -m benchmarking.setup.check_schema_stress_runtime'
  container python -c 'import importlib.metadata as m; assert m.version("xgrammar")=="0.2.8"; print("Three-mode runtime pinned; no LMQL",flush=True)'
  container bash -c 'cd /workspace && exec python -m benchmarking.grammar_headroom.run_headroom44 "$@"' _ \
    --phase "$PHASE" --workers "$TOTAL_WORKERS" --worker-index "$index" \
    --session-deadline "$HEADROOM44_DEADLINE" --output "/scratch/headroom44-workers/$RUN_NAME/worker-$index"
  container python /workspace/benchmarking/setup/finalize_headroom_results.py "/scratch/headroom44-workers/$RUN_NAME/worker-$index"
  exit 0
fi
test ! -e "$OUT_HOST"
mkdir -p "$DEP_HOST" "$WORK_ROOT"
echo "STAGE dependencies job=$SLURM_JOB_ID phase=$PHASE nodes=$SLURM_NNODES run=$RUN_NAME"
if [[ ! -f "$DEP_HOST/.installed" ]]; then
  container python -m pip install --no-deps --upgrade --target "/scratch/structured-generation-deps-$REQ_HASH" -r "/workspace/$REQ"
  touch "$DEP_HOST/.installed"
fi
END_EPOCH="$(squeue -h -j "$SLURM_JOB_ID" -o %e | xargs -I{} date -d '{}' +%s)"
export HEADROOM44_DEADLINE="$((END_EPOCH-180))"
srun --label --kill-on-bad-exit=1 --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" --ntasks-per-node=1 \
  bash scripts/execute_headroom44_vista.sh worker
if [[ "$((WORKER_OFFSET+SLURM_NNODES))" -lt "$TOTAL_WORKERS" ]]; then
  echo 'STAGE batch_complete_raw_workers_sealed_remaining_shards_pending'
  exit 0
fi
workers=()
for ((i=0;i<TOTAL_WORKERS;i++)); do workers+=("/scratch/headroom44-workers/$RUN_NAME/worker-$i"); done
container bash -c 'cd /workspace && python -m benchmarking.grammar_headroom.structured_generation_merge --output "$1" "${@:2}"' _ \
  "/scratch/headroom_results/$RUN_NAME" "${workers[@]}"
container python /workspace/benchmarking/setup/finalize_headroom_results.py "/scratch/headroom_results/$RUN_NAME"
echo 'STAGE complete_raw_ready_for_mac_verification'
