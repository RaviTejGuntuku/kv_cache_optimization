#!/usr/bin/env bash
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Requires a Vista Slurm allocation' >&2; exit 1; }
MODE="${MODE:?MODE=pilot or full required}"
[[ "$MODE" == pilot || "$MODE" == full ]] || exit 1
RUN_NAME="${RUN_NAME:?Fresh run name required}"
[[ "$RUN_NAME" =~ ^[0-9]{8}T[0-9]{6}Z__schema_stress_(pilot|full)$ ]] || exit 1
[[ "$RUN_NAME" == *"_${MODE}" ]] || exit 1
REPO_ROOT="${REPO_ROOT:-$SCRATCH/kv_cache_research}"
IMAGE="${IMAGE:-$SCRATCH/containers/kv-cache-research_vista-cu128.sif}"
test -f "$IMAGE"
test ! -e "$SCRATCH/headroom_results/$RUN_NAME"
set +u
module load tacc-apptainer
set -u
cd "$REPO_ROOT"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
REQ=experiments/specs/20261108__benchmark_schema_stress/requirements.txt
REQ_HASH="$(sha256sum "$REQ" | cut -c 1-12)"
DEP_HOST="$SCRATCH/schema-stress-deps-$REQ_HASH"
DEP_CONTAINER="/scratch/schema-stress-deps-$REQ_HASH"
mkdir -p "$DEP_HOST" "$SCRATCH/hf_home" "$SCRATCH/headroom_results"
container() {
  apptainer exec --nv --bind "$REPO_ROOT:/workspace" --bind "$SCRATCH:/scratch" \
    --env "PYTHONPATH=$DEP_CONTAINER:/workspace" --env HF_HOME=/scratch/hf_home \
    --env HF_XET_HIGH_PERFORMANCE=1 \
    --env OMP_NUM_THREADS=8 --env TOKENIZERS_PARALLELISM=false --env PYTHONUNBUFFERED=1 \
    "$IMAGE" "$@"
}
echo "STAGE prepare job=$SLURM_JOB_ID run=$RUN_NAME image=$IMAGE"
if [[ ! -f "$DEP_HOST/.installed" ]]; then
  container python -m pip install --no-deps --upgrade --target "$DEP_CONTAINER" -r "/workspace/$REQ"
  touch "$DEP_HOST/.installed"
fi
OUT="/scratch/headroom_results/$RUN_NAME"
finalize() {
  local result=$?
  trap - EXIT
  if [[ -d "$SCRATCH/headroom_results/$RUN_NAME" ]]; then
    container bash -c 'cd /workspace && python -m benchmarking.grammar_headroom.analyze_schema_stress --run-dir "$1" --write-validation' _ "$OUT" || result=1
    for stream in out err; do
      local source="$SCRATCH/schema-stress-logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.$stream"
      if [[ -f "$source" ]]; then
        cp "$source" "$SCRATCH/headroom_results/$RUN_NAME/raw/slurm.$stream.log"
      fi
    done
    if [[ -f "$SCRATCH/schema-stress-logs/prefetch-$RUN_NAME.log" ]]; then
      cp "$SCRATCH/schema-stress-logs/prefetch-$RUN_NAME.log" "$SCRATCH/headroom_results/$RUN_NAME/raw/prefetch.log"
    fi
    container python /workspace/benchmarking/setup/finalize_headroom_results.py "$OUT" || result=1
  fi
  exit "$result"
}
trap finalize EXIT
echo 'STAGE runtime_contract'
container python /workspace/benchmarking/setup/check_schema_stress_runtime.py
echo 'STAGE schema_validation'
container bash -c 'cd /workspace && python -m benchmarking.grammar_headroom.validate_benchmark_stress'
# Network-only staging of later models overlaps the first model's pilot. No
# additional allocation, model instances, or GPU measurements are created.
container python /workspace/benchmarking/setup/prefetch_schema_stress_models.py \
  --cache /scratch/hf_home/transformers --skip-first \
  > "$SCRATCH/schema-stress-logs/prefetch-$RUN_NAME.log" 2>&1 &
PREFETCH_PID=$!
END_EPOCH="$(squeue -h -j "$SLURM_JOB_ID" -o %e | xargs -I{} date -d '{}' +%s)"
DEADLINE="$((END_EPOCH-120))"
echo "STAGE measurements phase=$MODE deadline=$DEADLINE"
container bash -c 'cd /workspace && python -m benchmarking.grammar_headroom.run_schema_stress --phase "$1" --output "$2" --deadline "$3"' _ "$MODE" "$OUT" "$DEADLINE"
wait "$PREFETCH_PID" || echo 'PREFETCH warning; see log (runner independently loads every required model)'
