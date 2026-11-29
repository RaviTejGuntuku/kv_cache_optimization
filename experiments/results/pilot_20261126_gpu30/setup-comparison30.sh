#!/usr/bin/env bash
set -euo pipefail
exec > /workspace/schema-comparison30/setup.log 2>&1
export DEBIAN_FRONTEND=noninteractive OPAMYES=1 OPAMROOTISOK=1
export HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
cd /workspace/schema-comparison30/source
printf 'STAGE dependencies\n'
apt-get -o DPkg::Lock::Timeout=600 update
apt-get -o DPkg::Lock::Timeout=600 install -y opam ocaml build-essential cmake libgmp-dev pkg-config curl
python -m pip install -c /workspace/schema-comparison30/torch-constraint.txt 'transformers==4.57.1' 'xgrammar==0.2.8' 'llguidance==1.9.1' 'jsonschema==4.25.1' 'jsonformer==0.12.0' requests sentencepiece
python - <<'PY' > /workspace/schema-comparison30/model-download.log 2>&1 &
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-8B',revision='b968826d9c46dd6066d109eabc6255188de91218',ignore_patterns=['*.gguf','*.bin'])
PY
DOWNLOAD=$!
printf 'STAGE compiler toolchain\n'
opam init --disable-sandboxing -y --bare
opam switch create default ocaml-system -y
opam install --switch=default dune.3.20.2 yojson uutf zarith -y -j 4
curl -fsSL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz -o /tmp/json.tar.xz
mkdir -p /tmp/json312 && tar -xf /tmp/json.tar.xz -C /tmp/json312 --strip-components=1
cmake -S /tmp/json312 -B /tmp/json312/build -DJSON_BuildTests=OFF
cmake --install /tmp/json312/build
# Node oracle needs a modern ECMAScript engine.
curl -fsSL https://nodejs.org/dist/v22.21.1/node-v22.21.1-linux-x64.tar.xz -o /tmp/node.tar.xz
tar -xf /tmp/node.tar.xz -C /usr/local --strip-components=1
printf 'STAGE frozen build\n'
opam exec --switch=default -- dune build --root implementation
opam exec --switch=default -- dune runtest --root implementation
cmake -S implementation -B implementation/build-linux -DCMAKE_BUILD_TYPE=Release
cmake --build implementation/build-linux --target schema-runtime mask-server -j 2
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
printf 'STAGE CPU smoke and preflight\n'
python -m unittest implementation.tests.test_jsonformer_baseline implementation.tests.test_live_comparison implementation.tests.test_runtime_session -v > /workspace/schema-comparison30/cpu-smoke.log 2>&1
PROFILE='{"significant_digits":16,"min_order":-12,"max_order":12}'
python -m implementation.preflight_tasks --manifest docs/benchmark_contract_tasks/tasks.json --output /workspace/schema-comparison30/primary-preflight.json --numeric-profile "$PROFILE"
python -m implementation.preflight_tasks --manifest docs/v26_corpus_smoke/tasks.json --output /workspace/schema-comparison30/supplemental-preflight.json --numeric-profile "$PROFILE"
wait "$DOWNLOAD"
python - <<'PY'
from huggingface_hub import snapshot_download
from implementation.tokenizer_bytes import byte_vocabulary
import json
from pathlib import Path
p=Path(snapshot_download('Qwen/Qwen3-8B',revision='b968826d9c46dd6066d109eabc6255188de91218',local_files_only=True))
v,e=byte_vocabulary(json.loads((p/'tokenizer.json').read_text()),json.loads((p/'tokenizer_config.json').read_text()))
Path('/workspace/schema-comparison30/vocabulary.json').write_text(json.dumps(dict(vocabulary=[list(b) for b in v],eos_id=e)))
PY
export HF_HUB_OFFLINE=1
COMMON=(--model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --conformance-only --max-tokens 2048 --numeric-profile "$PROFILE" --vocabulary /workspace/schema-comparison30/vocabulary.json --systems ours_local_masks plain xgrammar xgrammar_any_order llguidance jsonformer)
printf 'STAGE one-task GPU pilot\n'
python -u -m implementation.live_comparison "${COMMON[@]}" --tasks T01 --output /workspace/schema-comparison30/pilot.json > /workspace/schema-comparison30/pilot.log 2>&1
python - <<'PY'
import json
r=json.load(open('/workspace/schema-comparison30/pilot.json'))['results']
assert len(r)==6
assert all(x['result']['status']=='success' and x.get('schema_valid',False) for x in r),[(x['system'],x['result']) for x in r]
PY
printf 'STAGE primary 24 GPU tasks\n'
python -u -m implementation.live_comparison "${COMMON[@]}" --output /workspace/schema-comparison30/primary.json > /workspace/schema-comparison30/primary.log 2>&1
printf 'STAGE supplemental six GPU tasks\n'
python -u -m implementation.live_comparison "${COMMON[@]}" --manifest docs/v26_corpus_smoke/tasks.json --output /workspace/schema-comparison30/supplemental.json > /workspace/schema-comparison30/supplemental.log 2>&1
printf 'DONE comparison\n'
