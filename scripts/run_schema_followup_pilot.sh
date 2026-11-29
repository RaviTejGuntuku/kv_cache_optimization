#!/usr/bin/env bash
set -euo pipefail
: "FOLLOWUP_RUN_ID:?required"
: "FOLLOWUP_PILOT_DEADLINE:?required"
cd /root/kv_cache_research
export HF_HOME=/workspace/hf_home
export HF_XET_HIGH_PERFORMANCE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
python -m venv --system-site-packages /opt/schema-followup
/opt/schema-followup/bin/python -m pip install --no-deps 'transformers==4.57.1' 'huggingface-hub==0.36.2' 'xgrammar==0.2.8' 'jsonschema==4.25.1' 'accelerate==1.15.0' 'sentencepiece==0.2.2' 'protobuf==7.36.2' 'apache-tvm-ffi==0.1.15.post2' 'hf-xet==1.8.0' 'regex==2026.9.29' 'safetensors==0.8.0' 'tokenizers==0.22.2' 'typing-extensions==4.16.0' 'pydantic==2.14.2' 'pydantic-core==2.50.2' 'typing-inspection==0.4.4' 'annotated-types==0.8.0' 'tqdm==4.67.1'
/opt/schema-followup/bin/python -m unittest benchmarking.grammar_headroom.test_core benchmarking.grammar_headroom.test_constraints benchmarking.grammar_headroom.test_journal
remaining=$((FOLLOWUP_PILOT_DEADLINE - $(date +%s)))
[[ "$remaining" -gt 30 ]]
timeout --signal=TERM --kill-after=30 "$remaining" /opt/schema-followup/bin/python -u -m benchmarking.grammar_headroom.run_followup_blocks --plan experiments/results/schema-followup-prepared/pilot-plan.json --output "experiments/results/$FOLLOWUP_RUN_ID" --deadline "$FOLLOWUP_PILOT_DEADLINE"
