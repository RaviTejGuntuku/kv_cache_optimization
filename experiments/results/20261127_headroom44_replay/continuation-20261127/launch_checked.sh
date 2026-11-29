#!/usr/bin/env bash
# One-shot launch after setup; synthetic smokes are not benchmark cells.
set -euo pipefail
cd /root/kv_cache_research
export HF_HOME=/workspace/huggingface TOKENIZERS_PARALLELISM=false PYTHONPATH=.
export SCHEMA_COMPILER="$PWD/implementation/_build/default/compiler/compile.exe"
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
export SCHEMA_SOURCE_COMMIT=${1:?Deployment source commit required}
deadline=${2:?Approved session deadline epoch required}
evidence=/workspace/headroom-replay/continuation-20261127
grep -q 'STAGE .* setup-complete' "$evidence/setup/setup.log"
test "$(grep -c '^DOWNLOAD_COMPLETE ' "$evidence/model-download.log")" -eq 4
python "$evidence/verify_restored.py"
mkdir "$evidence/smoke"
models=('Qwen/Qwen3-8B' 'Qwen/Qwen3-14B' 'mistralai/Mistral-7B-Instruct-v0.3' 'mistralai/Mistral-Small-24B-Instruct-2501')
pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu python -u -m implementation.gpu.smoke_headroom_replay \
    --model "${models[$gpu]}" --output "$evidence/smoke/gpu-$gpu.json" \
    > "$evidence/smoke/gpu-$gpu.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
test "$status" -eq 0
echo 'ALL_FOUR_SYNTHETIC_SMOKES_PASSED'
bash implementation/gpu/continue_headroom_four.sh /workspace/headroom-replay \
  "$deadline" continuation-current-20261127
