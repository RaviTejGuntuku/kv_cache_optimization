#!/usr/bin/env bash
# Continuation of the frozen 388/432 run; no completed cells are rerun.
set -euo pipefail
cd /root/kv_cache_research
export HF_HOME=/workspace/huggingface TOKENIZERS_PARALLELISM=false
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
out=/workspace/schema-session/expanded-results
common=(--manifest experiments/specs/expanded_comparison/tasks.json --repeats 1
 --schema-cache shared --baseline-cache shared --mask-cache shared
 --numeric-profile '{"significant_digits":16,"min_order":-12,"max_order":12}'
 --conformance-only --baseline-brevity --conformance-context full
 --max-tokens 8192 --max-hole-tokens 1024 --max-output-bytes 32768 --max-context 32768
 --vocabulary /workspace/schema-session/vocabulary.json)
for shard in resume-tail resume-seven; do
  if [[ -e "$out/$shard.json" ]]; then
    echo "Refusing to overwrite $shard" >&2
    exit 2
  fi
done
python -m implementation.live_comparison "${common[@]}" \
 --tasks B-sp_18_Normalized --systems llguidance jsonformer \
 --output "$out/resume-tail.json"
python -m implementation.live_comparison "${common[@]}" \
 --tasks B-o30342 B-kb_1050_Normalized B-o30221 B-o30988 B-kb_793_Normalized B-kb_835_Normalized B-kb_831_Normalized \
 --systems ours_local_masks plain xgrammar xgrammar_any_order llguidance jsonformer \
 --output "$out/resume-seven.json"
printf 'expanded_continuation_COMPLETE\n'
