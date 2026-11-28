#!/usr/bin/env bash
# Run on the authorized pod after setup_pilot.sh finishes successfully.
set -euo pipefail
cd /root/kv_cache_research
export HF_HOME=/workspace/huggingface
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
export TOKENIZERS_PARALLELISM=false
out=/workspace/schema-session/results
mkdir -p "$out"
python -m implementation.tokenizer_bytes /workspace/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c --output /workspace/schema-session/vocabulary.json
mode=${1:-pilot}
selection=()
budget=2048
case "$mode" in
  pilot) selection=(--tasks D13 benchmark-control-04 benchmark-stress-35); budget=512 ;;
  full) ;;
  *) echo 'Expected pilot or full' >&2; exit 2 ;;
esac
python -m implementation.live_comparison \
 --manifest experiments/specs/mvp_first_results_15.json "${selection[@]}" \
 --systems ours_local_masks plain xgrammar xgrammar_any_order llguidance \
 --numeric-profile '{"significant_digits":16,"min_order":-12,"max_order":12}' \
 --conformance-only --max-tokens "$budget" \
 --vocabulary /workspace/schema-session/vocabulary.json --output "$out/$mode-$budget.json"
printf '%s_COMPLETE\n' "$mode"
