#!/usr/bin/env bash
# Run inside one already-created, independently guarded L40S pod.
set -euo pipefail
model=${1:?model}
deadline=${2:?administrative Unix deadline}
revision=${3:?source revision}
setup_mode=${4:-setup}
results=/workspace/schemamason/results
mkdir -p "$results"
stage=setup
finish() {
  code=$?
  python -c 'import json,sys,time; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps(dict(exit_code=int(sys.argv[2]),stage=sys.argv[3],finished_at=time.time())))' "$results/worker.exit.json" "$code" "$stage"
}
trap finish EXIT
export HF_HOME=/workspace/huggingface
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export SCHEMA_COMPILER="$PWD/implementation/_build/default/compiler/compile.exe"
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
if [[ "$setup_mode" == setup ]]; then
  bash scripts/setup_schemamason_runpod.sh "$results/setup"
else
  grep -q 'STAGE .* setup-complete' "$results/setup/setup.log"
fi
stage=freeze
python - <<'PY'
import hashlib,json,os
from pathlib import Path
root=Path.cwd()
files=[]
for directory in ('implementation','benchmarking','scripts','experiments/specs'):
    for path in (root/directory).rglob('*'):
        if path.is_file() and not any(part.startswith(('build','_build','.','__pycache__')) for part in path.relative_to(root).parts):
            files.append(path)
Path('/workspace/schemamason/results/source-sha256.json').write_text(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)},indent=2))
Path('/workspace/schemamason/results/pod.json').write_text(json.dumps({'pod_id':os.environ.get('RUNPOD_POD_ID'),'gpu_count':os.environ.get('RUNPOD_GPU_COUNT')}))
PY
stage=smoke
echo "STAGE synthetic-smoke $model"
python -m implementation.gpu.smoke_schemamason --model "$model" --output "$results/smoke" --session-deadline "$deadline"
stage=scheduled
echo "STAGE scheduled-240 $model"
python -m implementation.prompt_optimization_tacc \
  --stage compare --model "$model" --output "$results/full" \
  --source-revision "$revision" --session-deadline "$deadline" \
  --systems ours xgrammar_any_order llguidance unconstrained \
  --strict-determinism --seed 0 --repetitions 1 --weight-precision bf16 \
  --schema-context omit --semantic-scoring revised60-facts-v1 \
  --template experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json \
  --tasks experiments/specs/revised_semantic60/tasks.json \
  --split experiments/specs/revised_semantic60/split.json --generation-seconds 300
stage=complete
echo "STAGE complete $model"
