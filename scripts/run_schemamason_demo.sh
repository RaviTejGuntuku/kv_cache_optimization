#!/usr/bin/env bash
# Run inside the separately authorized demo pod, after setup completes.
set -euo pipefail
export HF_HOME=/workspace/huggingface TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export SCHEMA_COMPILER="$PWD/implementation/_build/default/compiler/compile.exe"
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
test -x "$SCHEMA_COMPILER"
test -x "$SCHEMA_RUNTIME"
exec python -m implementation.gpu.demo_server --model Qwen/Qwen3-8B \
  --output "${1:?Fresh absolute result directory required}" --port "${2:-8788}"
