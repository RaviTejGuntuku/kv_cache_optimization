#!/usr/bin/env bash
# Run only on an explicitly authorized pod after setup_pilot.sh succeeds.
set -euo pipefail
cd /root/kv_cache_research
export HF_HOME=/workspace/huggingface TOKENIZERS_PARALLELISM=false
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
out=/workspace/schema-session/warm-results
mkdir -p "$out"
python -m implementation.tokenizer_bytes /workspace/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c --output /workspace/schema-session/vocabulary.json
mode=${1:-pilot}
selection=()
systems=(ours_local_masks plain xgrammar xgrammar_any_order llguidance jsonformer)
context=full
repeats=3
case "$mode" in
  pilot) selection=(--tasks benchmark-control-04 T08); repeats=2 ;;
  full) ;;
  local) systems=(ours_local_masks); context=local ;;
  *) echo 'Expected pilot, full, or local' >&2; exit 2 ;;
esac
python -m implementation.live_comparison \
 --manifest experiments/specs/mvp_first_results_15.json "${selection[@]}" \
 --systems "${systems[@]}" --repeats "$repeats" \
 --schema-cache shared --baseline-cache shared --mask-cache shared \
 --numeric-profile '{"significant_digits":16,"min_order":-12,"max_order":12}' \
 --conformance-only --baseline-brevity --conformance-context "$context" \
 --max-tokens 8192 --max-hole-tokens 1024 --max-output-bytes 32768 --max-context 32768 \
 --vocabulary /workspace/schema-session/vocabulary.json --output "$out/$mode-8192.json"
printf '%s_COMPLETE\n' "$mode"
