#!/usr/bin/env bash
set -euo pipefail
cd /root/kv_cache_research
export HF_HOME=/workspace/huggingface TOKENIZERS_PARALLELISM=false
common=(--numeric-profile '{"significant_digits":16,"min_order":-12,"max_order":12}' --conformance-only --max-tokens 2048 --vocabulary /workspace/schema-session/vocabulary.json)
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
printf 'STAGE same-host old mask three-task control\n'
python -m implementation.live_comparison --manifest experiments/specs/mvp_first_results_15.json --tasks D13 benchmark-stress-35 benchmark-stress-12 --systems ours_local_masks "${common[@]}" --output /workspace/schema-session/results/mask-before-3.json
export SCHEMA_RUNTIME="$PWD/implementation/build-optimized/schema-runtime"
printf 'STAGE optimized mask all 15 tasks\n'
python -m implementation.live_comparison --manifest experiments/specs/mvp_first_results_15.json --systems ours_local_masks "${common[@]}" --output /workspace/schema-session/results/optimized-15.json
printf 'STAGE baseline brevity control\n'
python -m implementation.live_comparison --manifest experiments/specs/mvp_brevity_control_4.json --systems plain xgrammar xgrammar_any_order llguidance --baseline-brevity "${common[@]}" --output /workspace/schema-session/results/brevity-control-4.json
printf 'VALIDATION_COMPLETE\n'
