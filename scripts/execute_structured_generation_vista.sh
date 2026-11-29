#!/usr/bin/env bash
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Requires a Vista allocation'; exit 1; }
RUN_NAME="${RUN_NAME:?}"
PHASE="${PHASE:?}"
[[ "$RUN_NAME" =~ ^[0-9]{8}T[0-9]{6}Z__structured_generation_headroom_(pilot|full)$ ]] || exit 1
[[ "$PHASE" == pilot || "$PHASE" == full ]] || exit 1
MODEL_IDS="${MODEL_IDS:-Qwen/Qwen3-8B}"
export TOTAL_WORKERS="${TOTAL_WORKERS:-$SLURM_NNODES}"
export WORKER_OFFSET="${WORKER_OFFSET:-0}"
[[ "$TOTAL_WORKERS" == "$SLURM_NNODES" || ( "$TOTAL_WORKERS" == 4 && "$SLURM_NNODES" == 2 ) ]] || exit 1
[[ "$WORKER_OFFSET" == 0 || ( "$WORKER_OFFSET" == 2 && "$TOTAL_WORKERS" == 4 ) ]] || exit 1
REPO_ROOT="$SCRATCH/kv_cache_research"
IMAGE="$SCRATCH/containers/kv-cache-research_vista-cu128.sif"
test -f "$IMAGE"
set +u
module load tacc-apptainer
set -u
cd "$REPO_ROOT"
REQ=experiments/specs/structured_generation_headroom/requirements-smoke.txt
REQ_HASH="$(sha256sum "$REQ" | cut -c 1-12)"
DEP_HOST="$SCRATCH/structured-generation-deps-$REQ_HASH"
WORK_ROOT="$SCRATCH/structured-generation-workers/$RUN_NAME"
OUT_HOST="$SCRATCH/headroom_results/$RUN_NAME"
container() {
  apptainer exec --nv --bind "$REPO_ROOT:/workspace" --bind "$SCRATCH:/scratch" \
    --env "PYTHONPATH=/scratch/structured-generation-deps-$REQ_HASH:/workspace" \
    --env HF_HOME=/scratch/hf_home --env TRANSFORMERS_CACHE=/scratch/hf_home/transformers \
    --env OMP_NUM_THREADS=8 --env PYTHONUNBUFFERED=1 --env TOKENIZERS_PARALLELISM=false \
    "$IMAGE" "$@"
}
if [[ "${1:-}" == worker ]]; then
  worker_index="$((SLURM_PROCID+WORKER_OFFSET))"
  echo "STAGE runtime_contract worker=$worker_index host=$(hostname)"
  container bash -c 'cd /workspace && python -m benchmarking.setup.check_schema_stress_runtime'
  container python -c 'import xgrammar; import importlib.metadata as m; assert m.version("xgrammar")=="0.2.8"; print("XGrammar pin passed; LMQL excluded",flush=True)'
  extra=()
  [[ "$PHASE" != pilot ]] || extra+=(--pilot-warm)
  container bash -c 'cd /workspace && exec python -m benchmarking.grammar_headroom.run_structured_generation "$@"' _ \
    --phase "$PHASE" --model-ids "$MODEL_IDS" --systems unconstrained,xgrammar,llguidance \
    --workers "$TOTAL_WORKERS" --worker-index "$worker_index" \
    --session-deadline "$STRUCTURED_GENERATION_DEADLINE" \
    --output "/scratch/structured-generation-workers/$RUN_NAME/worker-$worker_index" "${extra[@]}"
  exit 0
fi
test ! -e "$OUT_HOST"
if [[ "$WORKER_OFFSET" == 0 ]]; then
  test ! -e "$WORK_ROOT"
else
  for ((i=0;i<WORKER_OFFSET;i++)); do test -f "$WORK_ROOT/worker-$i/artifact_inventory.json"; done
fi
mkdir -p "$DEP_HOST" "$WORK_ROOT"
echo "STAGE dependencies job=$SLURM_JOB_ID nodes=$SLURM_NNODES phase=$PHASE models=$MODEL_IDS"
if [[ ! -f "$DEP_HOST/.installed" ]]; then
  container python -m pip install --no-deps --upgrade --target "/scratch/structured-generation-deps-$REQ_HASH" -r "/workspace/$REQ"
  touch "$DEP_HOST/.installed"
fi
END_EPOCH="$(squeue -h -j "$SLURM_JOB_ID" -o %e | xargs -I{} date -d '{}' +%s)"
export STRUCTURED_GENERATION_DEADLINE="$((END_EPOCH-180))"
finalize() {
  result=$?
  trap - EXIT
  if [[ "$result" == 0 && "$((WORKER_OFFSET+SLURM_NNODES))" -lt "$TOTAL_WORKERS" ]]; then
    for ((i=WORKER_OFFSET;i<WORKER_OFFSET+SLURM_NNODES;i++)); do
      container python /workspace/benchmarking/setup/finalize_headroom_results.py "/scratch/structured-generation-workers/$RUN_NAME/worker-$i" || exit 1
    done
    echo 'STAGE batch_staged_waiting_for_remaining_schema_shards'
    exit 0
  fi
  if [[ ! -d "$OUT_HOST" ]]; then
    mkdir -p "$OUT_HOST/raw"
    cp -a "$WORK_ROOT" "$OUT_HOST/raw/failed-workers"
    result=1
  fi
  container python /workspace/benchmarking/setup/finalize_headroom_results.py "/scratch/headroom_results/$RUN_NAME" || result=1
  exit "$result"
}
trap finalize EXIT
srun --label --kill-on-bad-exit=1 --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" --ntasks-per-node=1 \
  bash scripts/execute_structured_generation_vista.sh worker
if [[ "$((WORKER_OFFSET+SLURM_NNODES))" -lt "$TOTAL_WORKERS" ]]; then exit 0; fi
workers=()
for ((i=0;i<TOTAL_WORKERS;i++)); do workers+=("/scratch/structured-generation-workers/$RUN_NAME/worker-$i"); done
container bash -c 'cd /workspace && python -m benchmarking.grammar_headroom.structured_generation_merge --output "$1" "${@:2}"' _ \
  "/scratch/headroom_results/$RUN_NAME" "${workers[@]}"
echo 'STAGE completed_raw_only_ready_for_mac_verification'
