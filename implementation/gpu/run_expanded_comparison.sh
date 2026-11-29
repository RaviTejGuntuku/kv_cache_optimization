#!/usr/bin/env bash
# Requires a specifically authorized GPU session and current native builds.
set -euo pipefail
cd /root/kv_cache_research
export HF_HOME=/workspace/huggingface TOKENIZERS_PARALLELISM=false
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
out=/workspace/schema-session/expanded-results
mkdir -p "$out"
mode=${1:-pilot}
selection=()
systems=(ours_local_masks plain xgrammar xgrammar_any_order llguidance jsonformer)
context=full
case "$mode" in
  pilot) selection=(--tasks T07 B-kb_831_Normalized) ;;
  full) ;;
  local) systems=(ours_local_masks); context=local ;;
  *) echo 'Expected pilot, full, or local' >&2; exit 2 ;;
esac
if [[ -e "$out/$mode-8192.json" ]]; then
  echo "Refusing to overwrite existing $mode results" >&2
  exit 2
fi
python -m implementation.live_comparison \
 --manifest experiments/specs/expanded_comparison/tasks.json "${selection[@]}" \
 --systems "${systems[@]}" --repeats 1 \
 --schema-cache shared --baseline-cache shared --mask-cache shared \
 --numeric-profile '{"significant_digits":16,"min_order":-12,"max_order":12}' \
 --conformance-only --baseline-brevity --conformance-context "$context" \
 --max-tokens 8192 --max-hole-tokens 1024 --max-output-bytes 32768 --max-context 32768 \
 --vocabulary /workspace/schema-session/vocabulary.json --output "$out/$mode-8192.json"
printf 'expanded_%s_COMPLETE\n' "$mode"
