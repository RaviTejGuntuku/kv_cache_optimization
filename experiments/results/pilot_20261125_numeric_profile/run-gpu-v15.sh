#!/bin/bash
set -euo pipefail
cd /root/kv_cache_research/numeric-v15-snapshot
export HF_HOME=/workspace/huggingface
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
python -u -m implementation.live_comparison --manifest docs/benchmark_contract_tasks/tasks.json --tasks T14 T19 --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --vocabulary vocabulary-8b.json --max-tokens 2048 --numeric-profile '{"significant_digits":16,"min_order":-12,"max_order":12}' --output experiments/results/pilot_20261125_numeric_profile/t14-t19-8b-2048.json
