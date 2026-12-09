#!/usr/bin/env bash
set -euo pipefail
model=${1:?model}; revision=${2:?source revision}
export HF_HOME=/workspace/huggingface TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export SCHEMA_COMPILER="$PWD/implementation/_build/default/compiler/compile.exe"
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
results=/workspace/schemamason-per-hole/results
mkdir -p "$results"
stage=setup
finish() { code=$?; python -c 'import json,sys,time; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps(dict(exit_code=int(sys.argv[2]),stage=sys.argv[3],finished_at=time.time())))' "$results/worker.exit.json" "$code" "$stage"; }
trap finish EXIT
if ! python -c 'import torch,transformers,xgrammar,llguidance; assert torch.__version__=="2.9.0+cu128"; assert transformers.__version__=="4.57.1"'; then
 bash scripts/setup_schemamason_runpod.sh "$results/setup"
fi
stage=native-build-and-token-gate
# Archived source can have older mtimes than an existing object file. Never
# trust an incremental build to identify the runtime used by this experiment.
cmake -S implementation -B implementation/build-linux -DCMAKE_BUILD_TYPE=Release
cmake --build implementation/build-linux --clean-first -j 4
sha256sum "$SCHEMA_RUNTIME" "$(dirname "$SCHEMA_RUNTIME")/mask-server" > "$results/native-binaries.sha256"
python -m unittest implementation.tests.test_token_completion
stage=smoke
python -m implementation.gpu.smoke_schemamason --model "$model" --output "$results/smoke" --max-hole-tokens 512 --context-headroom-tokens 8
common=(--stage compare --model "$model" --source-revision "$revision" --systems ours --strict-determinism --seed 0 --repetitions 1 --weight-precision bf16 --schema-context omit --semantic-scoring revised60-facts-v1 --template experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json --tasks experiments/specs/revised_semantic60/tasks.json --split experiments/specs/revised_semantic60/split.json --generation-seconds 300 --max-hole-tokens 512 --context-headroom-tokens 8 --hole-token-limits experiments/specs/per_hole_token_rerun/limits.json)
stage=pilot
python -m implementation.prompt_optimization_tacc "${common[@]}" --output "$results/pilot" --ids M-eval-277 M-eval-283 T12
python - "$results" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);rows=[json.loads(p.read_text()) for p in (r/'pilot/evaluations').glob('*/result.json')]
passed=len(rows)==3 and all(x['status']=='valid_completion' for x in rows)
(r/'preparation-pilot.json').write_text(json.dumps(dict(passed=passed,scope='GPU generation pilot: three previously rejected tasks',statuses=[(x['id'],x['status']) for x in rows])))
assert passed, 'Newly admitted GPU pilot failed; full run withheld'
PY
stage=waiting-for-pilot-review
while [[ ! -e "$results/RELEASE_FULL_RUN" ]]; do sleep 10; done
mapfile -t remaining < <(python -c 'import json; print("\n".join(t["id"] for t in json.load(open("experiments/specs/revised_semantic60/tasks.json"))["tasks"] if t["id"] not in {"M-eval-277","M-eval-283","T12"}))')
stage=full
python -m implementation.prompt_optimization_tacc "${common[@]}" --output "$results/full" --ids "${remaining[@]}"
stage=complete
