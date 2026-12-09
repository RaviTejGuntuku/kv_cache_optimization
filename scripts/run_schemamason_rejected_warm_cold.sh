#!/usr/bin/env bash
set -euo pipefail
revision=${1:?source revision}
export HF_HOME=/workspace/huggingface TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export SCHEMA_COMPILER="$PWD/implementation/_build/default/compiler/compile.exe"
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
results=/workspace/schemamason-rejected-warm-cold-20261209/results
mkdir -p "$results"
stage=setup
finish() { code=$?; python -c 'import json,sys,time; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps(dict(exit_code=int(sys.argv[2]),stage=sys.argv[3],finished_at=time.time())))' "$results/worker.exit.json" "$code" "$stage"; }
trap finish EXIT
if ! python -c 'import torch,transformers,xgrammar,llguidance; assert torch.__version__=="2.9.0+cu128"; assert transformers.__version__=="4.57.1"'; then
 bash scripts/setup_schemamason_runpod.sh "$results/setup"
fi
stage=native-build-and-token-gate
cmake -S implementation -B implementation/build-linux -DCMAKE_BUILD_TYPE=Release
cmake --build implementation/build-linux --clean-first -j 4
sha256sum "$SCHEMA_RUNTIME" "$(dirname "$SCHEMA_RUNTIME")/mask-server" > "$results/native-binaries.sha256"
python -m unittest implementation.tests.test_token_completion implementation.tests.test_context_plan implementation.tests.test_preserved_context_admission
for model in Qwen/Qwen3-8B Qwen/Qwen3-4B; do
 stage="$model"
 python -m implementation.gpu.rejected_warm_cold --model "$model" --source-revision "$revision" --output "$results/${model##*/}"
done
stage=complete
