#!/usr/bin/env bash
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Requires a Vista allocation'; exit 1; }
RUN_NAME="${RUN_NAME:?}"
[[ "$RUN_NAME" =~ ^[0-9]{8}T[0-9]{6}Z__structured_generation_headroom_smoke$ ]] || exit 1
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
OUT_HOST="$SCRATCH/headroom_results/$RUN_NAME"
test ! -e "$OUT_HOST"
mkdir -p "$DEP_HOST"
container() {
  apptainer exec --nv --bind "$REPO_ROOT:/workspace" --bind "$SCRATCH:/scratch" \
    --env "PYTHONPATH=/scratch/structured-generation-deps-$REQ_HASH:/workspace" \
    --env HF_HOME=/scratch/hf_home --env TRANSFORMERS_CACHE=/scratch/hf_home/transformers \
    --env OMP_NUM_THREADS=8 --env PYTHONUNBUFFERED=1 --env TOKENIZERS_PARALLELISM=false \
    "$IMAGE" "$@"
}
echo "STAGE dependencies job=$SLURM_JOB_ID host=$(hostname)"
if [[ ! -f "$DEP_HOST/.installed" ]]; then
  container python -m pip install --no-deps --upgrade --target "/scratch/structured-generation-deps-$REQ_HASH" -r "/workspace/$REQ"
  touch "$DEP_HOST/.installed"
fi
echo 'STAGE runtime_contract'
container bash -c 'cd /workspace && python -m benchmarking.setup.check_schema_stress_runtime'
container python -c 'import importlib.metadata as m; import xgrammar; assert m.version("xgrammar")=="0.2.8"; print("XGrammar",m.version("xgrammar"),flush=True)'
finalize() {
  result=$?
  trap - EXIT
  if [[ -d "$OUT_HOST" ]]; then
    container python /workspace/benchmarking/setup/finalize_headroom_results.py "/scratch/headroom_results/$RUN_NAME" || result=1
  fi
  exit "$result"
}
trap finalize EXIT
echo 'STAGE reasoning_on_model_integration_smoke'
container bash -c 'cd /workspace && exec python -m benchmarking.grammar_headroom.run_structured_generation "$@"' _ \
  --phase primary --integration-smoke --model-ids Qwen/Qwen3-8B \
  --task-ids benchmark-stress-35 --systems unconstrained,xgrammar,llguidance --seeds 0 \
  --output "/scratch/headroom_results/$RUN_NAME"
echo 'STAGE smoke_finished'
