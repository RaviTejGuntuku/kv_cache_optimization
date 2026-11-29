#!/usr/bin/env bash
set -euo pipefail
exec > /workspace/schema-comparison30/jsonformer-capped.log 2>&1
while test -r /proc/8394/cmdline && grep -aq setup-comparison30 /proc/8394/cmdline; do sleep 10; done
export HF_HOME=/workspace/huggingface HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
cd /workspace/schema-comparison30/source-jsonformer-fixed
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
COMMON=(--model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --conformance-only --max-tokens 2048 --systems jsonformer)
printf 'START corrected JSONformer primary\n'
python -u -m implementation.live_comparison "${COMMON[@]}" --output /workspace/schema-comparison30/jsonformer-capped-primary.json
printf 'START corrected JSONformer supplemental\n'
python -u -m implementation.live_comparison "${COMMON[@]}" --manifest docs/v26_corpus_smoke/tasks.json --output /workspace/schema-comparison30/jsonformer-capped-supplemental.json
printf 'DONE corrected JSONformer\n'
