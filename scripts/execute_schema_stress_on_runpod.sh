#!/usr/bin/env bash
set -euo pipefail
MODE="${MODE:?MODE=pilot or full required}"
[[ "$MODE" == pilot || "$MODE" == full ]] || exit 1
RUN_NAME="${RUN_NAME:?Fresh run name required}"
[[ "$RUN_NAME" =~ ^[0-9]{8}T[0-9]{6}Z__schema_stress_(pilot|full)$ ]] || exit 1
[[ "$RUN_NAME" == *"_${MODE}" ]] || exit 1
SESSION_DEADLINE="${SESSION_DEADLINE:?Approved session deadline required}"
export SCHEMA_STRESS_PLATFORM=runpod
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export HF_HOME=/workspace/hf_home TRANSFORMERS_CACHE=/workspace/hf_home/hub
export HF_XET_HIGH_PERFORMANCE=1
cd "${RUNPOD_REMOTE_ROOT:-/root/kv_cache_research}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
test ! -e "/workspace/headroom_results/$RUN_NAME"
mkdir -p /workspace/schema-stress-logs /workspace/headroom_results
if [[ ! -x /workspace/schema-stress-env/bin/python ]]; then
  python -m venv --system-site-packages /workspace/schema-stress-env
fi
PYTHON=/workspace/schema-stress-env/bin/python
REQ="${SCHEMA_STRESS_SPEC:-experiments/specs/20261108__benchmark_schema_stress}/requirements.txt"
REQ_HASH="$(sha256sum "$REQ" | cut -c 1-12)"
if [[ ! -f "/workspace/schema-stress-env/.dependency-closure-$REQ_HASH" ]]; then
  "$PYTHON" -c 'import importlib.metadata as m; print("torch=="+m.version("torch"))' > /workspace/schema-stress-env/torch-constraint.txt
  "$PYTHON" -m pip install -r "$REQ" -c /workspace/schema-stress-env/torch-constraint.txt
  touch "/workspace/schema-stress-env/.dependency-closure-$REQ_HASH"
fi
OUT="/workspace/headroom_results/$RUN_NAME"
finalize() {
  local result=$?
  trap - EXIT
  if [[ -d "$OUT" ]]; then
    "$PYTHON" -m benchmarking.grammar_headroom.analyze_schema_stress --run-dir "$OUT" --write-validation || result=1
    for stream in out err; do
      if [[ -f "/workspace/schema-stress-logs/$RUN_NAME.$stream" ]]; then
        cp "/workspace/schema-stress-logs/$RUN_NAME.$stream" "$OUT/raw/launcher.$stream.log"
      fi
    done
    "$PYTHON" benchmarking/setup/finalize_headroom_results.py "$OUT" || result=1
  fi
  exit "$result"
}
trap finalize EXIT
"$PYTHON" benchmarking/setup/check_schema_stress_runtime.py --platform runpod
"$PYTHON" -m benchmarking.grammar_headroom.validate_benchmark_stress
"$PYTHON" benchmarking/setup/prefetch_schema_stress_models.py --cache "$HF_HOME/hub" --skip-first \
  > "/workspace/schema-stress-logs/prefetch-$RUN_NAME.log" 2>&1 &
PREFETCH_PID=$!
"$PYTHON" -m benchmarking.grammar_headroom.run_schema_stress --phase "$MODE" --output "$OUT" --deadline "$((SESSION_DEADLINE-180))"
wait "$PREFETCH_PID" || echo 'PREFETCH warning; runner independently loads each required model'
