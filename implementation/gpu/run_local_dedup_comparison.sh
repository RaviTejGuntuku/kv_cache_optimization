#!/usr/bin/env bash
# Follow-up ablation; requires an explicitly authorized GPU session.
set -euo pipefail
cd /root/kv_cache_research
export HF_HOME=/workspace/huggingface TOKENIZERS_PARALLELISM=false
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
mode=${1:-pilot}
selection=()
repeats=3
case "$mode" in
  pilot) selection=(--tasks benchmark-stress-35); repeats=1 ;;
  full) ;;
  *) echo 'Expected pilot or full' >&2; exit 2 ;;
esac
python -m implementation.live_comparison \
 --manifest experiments/specs/mvp_first_results_15.json "${selection[@]}" \
 --systems ours_local_masks --repeats "$repeats" \
 --schema-cache shared --baseline-cache shared --mask-cache shared \
 --numeric-profile '{"significant_digits":16,"min_order":-12,"max_order":12}' \
 --conformance-only --baseline-brevity --conformance-context local \
 --max-tokens 8192 --max-hole-tokens 1024 --max-output-bytes 32768 --max-context 32768 \
 --vocabulary /workspace/schema-session/vocabulary.json \
 --output "/workspace/schema-session/warm-results/local-dedup-$mode-8192.json"
printf 'local_dedup_%s_COMPLETE\n' "$mode"
