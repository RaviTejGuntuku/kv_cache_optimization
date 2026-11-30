#!/bin/bash
set -euo pipefail
TAG="$1"; MODEL="$2"; export CUDA_VISIBLE_DEVICES="$3"; DEADLINE="$4"; STAGE="$5"
ROOT=/workspace/feature60
cd "$ROOT/source"
export HF_HOME=/workspace/huggingface OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export SCHEMA_RUNTIME="$ROOT/source/implementation/build-linux/schema-runtime"
ARGS=(--output "$ROOT/$STAGE/$TAG" --model "$MODEL" --source-revision 60a08e490d05eb7828aa1064ff8a00ca572f6686 --container-digest sha256:cb154fcca15d1d6ce858cfa672b76505e30861ef981d28ec94bd44168767d853 --session-deadline "$DEADLINE")
if [[ "$STAGE" == pilot ]]; then
 ARGS+=(--ids "${PILOT_IDS:-benchson_test-sp_18_Normalized,mdonigian-eval-276,mdonigian-eval-392,mdonigian-eval-140,benchson_test-kb_899_Normalized}")
fi
status=0
python -m implementation.feature60_experiment "${ARGS[@]}" || status=$?
echo "$status" > "$ROOT/$STAGE-$TAG-exit-code"
exit "$status"
