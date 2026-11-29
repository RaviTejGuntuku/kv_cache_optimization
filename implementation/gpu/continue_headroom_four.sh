#!/usr/bin/env bash
# Invoke only on the specifically authorized four-GPU session after setup/smoke.
# Original started/attempt records must already be restored into OUTPUT.
set -euo pipefail
out=${1:?Original restored ledger output root required}
deadline=${2:?Authorized safety deadline epoch required}
cohort=${3:?New explicit continuation cohort name required}
export HF_HOME=${HF_HOME:-/workspace/huggingface}
export TOKENIZERS_PARALLELISM=false
export SCHEMA_COMPILER=${SCHEMA_COMPILER:-$PWD/implementation/_build/default/compiler/compile.exe}
export SCHEMA_RUNTIME=${SCHEMA_RUNTIME:-$PWD/implementation/build-linux/schema-runtime}
python - <<'PY'
import importlib.metadata as m
expected={'torch':'2.8.0+cu128','transformers':'4.57.1','xgrammar':'0.2.8','llguidance':'1.9.1','jsonschema':'4.25.1','accelerate':'1.16.0'}
for name, version in expected.items():
    actual=m.version(name)
    if actual != version: raise RuntimeError(f'{name}: expected {version}, got {actual}')
PY
python -m implementation.gpu.prepare_headroom_continuation --output "$out" --cohort "$cohort" \
  --compiler "$SCHEMA_COMPILER" --runtime "$SCHEMA_RUNTIME"
logs="$out/continuations/$cohort"
models=('Qwen/Qwen3-8B' 'Qwen/Qwen3-14B' 'mistralai/Mistral-7B-Instruct-v0.3' 'mistralai/Mistral-Small-24B-Instruct-2501')
pids=()
for gpu in 0 1 2 3; do
  # noclobber protects logs, and replay itself atomically reserves immutable IDs.
  (set -o noclobber; CUDA_VISIBLE_DEVICES=$gpu python -u -m implementation.headroom_replay \
    --model "${models[$gpu]}" --output "$out" --phase primary \
    --session-deadline "$deadline" > "$logs/gpu-$gpu.log" 2>&1) &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
