#!/usr/bin/env bash
# One already-authorized pod, one pinned model. Guard owns stop/deadline handling.
set -euo pipefail
model=${1:?model}; deadline=${2:?deadline}; revision=${3:?source revision}
export HF_HOME=/workspace/huggingface TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export SCHEMA_COMPILER="$PWD/implementation/_build/default/compiler/compile.exe"
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
results=${SCHEMAMASON_RESULTS_ROOT:-/workspace/schemamason-final-token/results}
deadline_args=()
if [[ "$deadline" != none ]]; then deadline_args=(--session-deadline "$deadline"); fi
mkdir -p "$results"
stage=setup
finish() { code=$?; python -c 'import json,sys,time; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps(dict(exit_code=int(sys.argv[2]),stage=sys.argv[3],finished_at=time.time())))' "$results/worker.exit.json" "$code" "$stage"; }
trap finish EXIT
if [[ "${SCHEMAMASON_RESUME_AFTER_SMOKE:-0}" == 1 ]]; then
  # Replace only the waiting supervisor after an authorized deadline extension.
  # Preserve setup and smoke artifacts; no measured cell may already exist.
  test ! -e "$results/full"
  python -c 'import json,sys; assert json.load(open(sys.argv[1]))["passed"] is True' "$results/smoke/smoke-checks.json"
else
  if [[ "${SCHEMAMASON_REUSE_SETUP:-0}" != 1 ]]; then
    bash scripts/setup_schemamason_runpod.sh "$results/setup"
  fi
  stage=smoke
  python -m implementation.gpu.smoke_schemamason --model "$model" --output "$results/smoke" "${deadline_args[@]}" --max-hole-tokens 4096 --context-headroom-tokens 8
fi
stage=waiting-for-four-model-smoke-gate
printf '%s\n' 'STAGE waiting-for-four-model-smoke-gate'
# The Mac controller releases this only after inspecting all four smoke results.
while [[ ! -e "$results/RELEASE_FULL_RUN" ]]; do
  [[ "$deadline" == none || $(date +%s) -lt "$deadline" ]] || exit 124
  sleep 10
done
stage=full
python -m implementation.prompt_optimization_tacc --stage compare --model "$model" --output "$results/full" \
 --source-revision "$revision" "${deadline_args[@]}" \
 --systems ours xgrammar_any_order llguidance unconstrained --strict-determinism --seed 0 --repetitions 1 \
 --weight-precision bf16 --schema-context omit --semantic-scoring revised60-facts-v1 \
 --template experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json \
 --tasks experiments/specs/revised_semantic60/tasks.json --split experiments/specs/revised_semantic60/split.json \
 --generation-seconds 300 --max-hole-tokens 4096 --context-headroom-tokens 8
stage=complete
