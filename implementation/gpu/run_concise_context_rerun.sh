#!/usr/bin/env bash
# Requires an existing authorized session and three idle GPUs; never provisions.
set -euo pipefail
out=${1:?Separate output ledger required}
deadline=${2:?Existing authorized session deadline required}
export HF_HOME=/workspace/huggingface
export TOKENIZERS_PARALLELISM=false
export SCHEMA_COMPILER="$PWD/implementation/_build/default/compiler/compile.exe"
export SCHEMA_RUNTIME=/root/kv_cache_research/implementation/build-linux/schema-runtime
mkdir -p "$out/logs" "$out/smoke"
# Check the exact preselected cells before reserving any measured attempt.
python - "$out" <<'PY'
import json,sys
from pathlib import Path
from implementation.headroom_replay import load_inputs,plan
from implementation.headroom_ablation import configure_cells
root=Path(sys.argv[1]); selection=json.loads((root/'selection-manifest.json').read_text())
_,manifest,_,hashes=load_inputs()
for case in selection['cases']:
    cells=configure_cells(plan(manifest,case['model'],hashes,[case['task_id']],['ours']),selection['experiment_id'],4096,'concise-v1')
    assert len(cells)==1 and cells[0]['attempt_id']==case['attempt_id']
assert len(selection['cases'])==7
PY
run_model() {
  local gpu=$1 model=$2
  shift 2
  export CUDA_VISIBLE_DEVICES="$gpu"
  # noclobber prevents accidental smoke/log replacement on a second invocation.
  (set -o noclobber; python -u -m implementation.gpu.smoke_headroom_replay \
    --model "$model" --hole-prompt-interface concise-v1 \
    --output "$out/smoke/gpu-$gpu.json" > "$out/logs/smoke-$gpu.log" 2>&1)
  (set -o noclobber; python -u -m implementation.headroom_replay \
    --model "$model" --tasks "$@" --systems ours --output "$out" \
    --experiment-id concise-context-rerun-20261127 --hole-prompt-interface concise-v1 \
    --final-budget 4096 --session-deadline "$deadline" > "$out/logs/gpu-$gpu.log" 2>&1)
}
run_model 0 Qwen/Qwen3-8B benchmark-stress-43 & p0=$!
run_model 2 mistralai/Mistral-7B-Instruct-v0.3 benchmark-stress-20 benchmark-stress-27 benchmark-stress-42 benchmark-stress-45 benchmark-control-16 & p2=$!
run_model 3 mistralai/Mistral-Small-24B-Instruct-2501 benchmark-stress-42 & p3=$!
status=0
for worker in "$p0" "$p2" "$p3"; do wait "$worker" || status=1; done
exit "$status"
