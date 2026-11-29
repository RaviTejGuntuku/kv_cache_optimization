#!/usr/bin/env bash
set -euo pipefail
: "JSON_HEADROOM_DEADLINE:?absolute Unix deadline required"
: "JSON_HEADROOM_RUN_ID:?run ID required"
cd /root/kv_cache_research
printf 'STAGE dependencies %s\n' "$(date -u +%FT%TZ)"
python -m venv --system-site-packages /opt/json-headroom-venv
/opt/json-headroom-venv/bin/python -m pip install 'transformers==4.57.1' 'jsonschema==4.25.1' 'huggingface-hub==0.36.2'
/opt/json-headroom-venv/bin/python -m unittest benchmarking.grammar_headroom.test_core
mkdir -p /workspace/headroom_results
export HF_HOME=/workspace/hf_home
remaining="$((JSON_HEADROOM_DEADLINE - $(date +%s)))"
[[ "$remaining" -gt 30 ]]
if [[ -n "${JSON_HEADROOM_STUDY:-}" ]]; then
  timeout --signal=TERM --kill-after=20 "$remaining" \
    /opt/json-headroom-venv/bin/python -u -m benchmarking.grammar_headroom.study \
    --spec "$JSON_HEADROOM_STUDY" \
    --output "/root/kv_cache_research/experiments/results/$JSON_HEADROOM_RUN_ID" \
    --phase "${JSON_HEADROOM_PHASE:-pilot}" --deadline "$((JSON_HEADROOM_DEADLINE - 30))"
  exit $?
fi
timeout --signal=TERM --kill-after=20 "$remaining" \
 /opt/json-headroom-venv/bin/python -u -m benchmarking.grammar_headroom.run \
 --cohort "${JSON_HEADROOM_COHORT:-experiments/specs/grammar_aware_compaction_headroom/cohort-v2.json}" \
 --output "/workspace/headroom_results/$JSON_HEADROOM_RUN_ID" --deadline "$JSON_HEADROOM_DEADLINE"
