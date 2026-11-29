#!/usr/bin/env bash
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Requires a Vista allocation'; exit 1; }
MODE="${MODE:?}"
RUN_NAME="${RUN_NAME:?}"
[[ "$MODE" == pilot || "$MODE" == full ]] || exit 1
[[ "$RUN_NAME" =~ ^[0-9]{8}T[0-9]{6}Z__schema_stress_(pilot|full)$ ]] || exit 1
[[ "$RUN_NAME" == *"_${MODE}" ]] || exit 1
SPEC="${SCHEMA_STRESS_SPEC:?}"
REPO_ROOT="$SCRATCH/kv_cache_research"
IMAGE="$SCRATCH/containers/kv-cache-research_vista-cu128.sif"
test -f "$IMAGE"
set +u
module load tacc-apptainer
set -u
cd "$REPO_ROOT"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
REQ="$SPEC/requirements.txt"
REQ_HASH="$(sha256sum "$REQ" | cut -c 1-12)"
DEP_HOST="$SCRATCH/schema-stress-deps-$REQ_HASH"
container() {
  apptainer exec --nv --bind "$REPO_ROOT:/workspace" --bind "$SCRATCH:/scratch" \
    --env "PYTHONPATH=/scratch/schema-stress-deps-$REQ_HASH:/workspace" \
    --env "SCHEMA_STRESS_SPEC=$SPEC" --env SCHEMA_STRESS_PLATFORM=vista \
    --env HF_HOME=/scratch/hf_home --env TRANSFORMERS_CACHE=/scratch/hf_home/transformers \
    --env OMP_NUM_THREADS=8 --env PYTHONUNBUFFERED=1 --env TOKENIZERS_PARALLELISM=false \
    "$IMAGE" "$@"
}
if [[ "${1:-}" == worker ]]; then
  echo "STAGE worker=$SLURM_PROCID host=$(hostname) runtime_contract"
  container python /workspace/benchmarking/setup/check_schema_stress_runtime.py
  extra=()
  [[ -z "${TASK_IDS:-}" ]] || extra+=(--task-ids "$TASK_IDS")
  container bash -c 'cd /workspace && exec python -m benchmarking.grammar_headroom.run_schema_stress "$@"' _ \
    --phase "$MODE" --output "/scratch/schema-stress-workers/$RUN_NAME/worker-$SLURM_PROCID" \
    --workers 4 --worker-index "$SLURM_PROCID" --deadline "$SCHEMA_STRESS_DEADLINE" "${extra[@]}"
  exit 0
fi
[[ "$SLURM_NNODES" == 4 ]] || { echo 'Requires exactly four nodes'; exit 1; }
test ! -e "$SCRATCH/headroom_results/$RUN_NAME"
mkdir -p "$DEP_HOST" "$SCRATCH/schema-stress-logs" "$SCRATCH/schema-stress-workers/$RUN_NAME" "$SCRATCH/schema-stress-batches"
if [[ ! -f "$DEP_HOST/.installed" ]]; then
  container python -m pip install --no-deps --upgrade --target "/scratch/schema-stress-deps-$REQ_HASH" -r "/workspace/$REQ"
  touch "$DEP_HOST/.installed"
fi
finalize() {
  result=$?
  trap - EXIT
  host_out="$SCRATCH/headroom_results/$RUN_NAME"
  if [[ ! -f "$host_out/run_manifest.json" ]]; then
    mkdir -p "$host_out/raw"
    cp -a "$SCRATCH/schema-stress-workers/$RUN_NAME" "$host_out/raw/failed-workers"
    result=1
  else
    container bash -c 'cd /workspace && python -m benchmarking.grammar_headroom.analyze_schema_stress --run-dir "$1" --write-validation' _ "/scratch/headroom_results/$RUN_NAME" || result=1
  fi
  for stream in out err; do
    cp "$SCRATCH/schema-stress-logs/schema-stress-$MODE-$SLURM_JOB_ID.$stream" "$host_out/raw/slurm.$stream.log" || result=1
  done
  container python /workspace/benchmarking/setup/finalize_headroom_results.py "/scratch/headroom_results/$RUN_NAME" || result=1
  exit "$result"
}
trap finalize EXIT
container bash -c 'cd /workspace && python -m benchmarking.grammar_headroom.validate_benchmark_stress'
END_EPOCH="$(squeue -h -j "$SLURM_JOB_ID" -o %e | xargs -I{} date -d '{}' +%s)"
export SCHEMA_STRESS_DEADLINE="$((END_EPOCH-300))"
echo "STAGE four_workers phase=$MODE job=$SLURM_JOB_ID deadline=$SCHEMA_STRESS_DEADLINE tasks=${TASK_IDS:-pilot}"
srun --label --kill-on-bad-exit=1 --nodes=4 --ntasks=4 --ntasks-per-node=1 bash scripts/execute_schema_stress_parallel_vista.sh worker
workers=()
for i in 0 1 2 3; do workers+=("/scratch/schema-stress-workers/$RUN_NAME/worker-$i"); done
container bash -c 'cd /workspace && python -m benchmarking.grammar_headroom.schema_stress_merge --output "$1" "${@:2}"' _ \
  "/scratch/schema-stress-batches/$RUN_NAME" "${workers[@]}"
batches=()
IFS=',' read -ra previous <<< "${PREVIOUS_RUNS:-}"
for name in "${previous[@]}"; do
  [[ -z "$name" ]] || batches+=("/scratch/schema-stress-batches/$name")
done
batches+=("/scratch/schema-stress-batches/$RUN_NAME")
container bash -c 'cd /workspace && python -m benchmarking.grammar_headroom.schema_stress_merge --output "$1" "${@:2}"' _ \
  "/scratch/headroom_results/$RUN_NAME" "${batches[@]}"
