#!/usr/bin/env bash
set -euo pipefail
cd /root/kv_cache_research
export DEBIAN_FRONTEND=noninteractive HF_HOME=/workspace/huggingface TOKENIZERS_PARALLELISM=false
apt-get install -y nodejs libgmp10 > /workspace/schema-session/dependencies.log 2>&1
python -m pip install 'transformers==4.57.1' 'xgrammar==0.2.8' 'llguidance==1.9.1' 'jsonschema==4.25.1' 'jsonformer==0.12.0' requests cmake >> /workspace/schema-session/dependencies.log 2>&1
printf 'Dependencies ready\n'
ldd implementation/_build/default/compiler/compile.exe
ldd implementation/build-linux/schema-runtime
curl -fsSL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz -o /tmp/schema-json.tar.xz
mkdir -p /tmp/schema-json-source
tar -xf /tmp/schema-json.tar.xz -C /tmp/schema-json-source --strip-components=1
cmake -S /tmp/schema-json-source -B /tmp/schema-json-build -DJSON_BuildTests=OFF
cmake --install /tmp/schema-json-build
cmake -S implementation -B implementation/build-optimized -DCMAKE_BUILD_TYPE=Release
cmake --build implementation/build-optimized --target mask-server finite-mask -j 4
cp implementation/build-linux/schema-runtime implementation/build-optimized/schema-runtime
export SCHEMA_RUNTIME="$PWD/implementation/build-optimized/schema-runtime"
python -m unittest implementation.tests.test_dfa_budget_distances implementation.tests.test_string_length_masks implementation.tests.test_excluded_dfa implementation.tests.test_mask_sessions implementation.tests.test_masks implementation.tests.test_mask_handoff implementation.tests.test_open_key_masks implementation.tests.test_mask_union implementation.tests.test_masked_benchmark implementation.tests.test_number_masks implementation.tests.test_integer_masks -q
printf 'Focused Linux tests passed\n'
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-4B',revision='1cfa9a7208912126459214e8b04321603b3df60c')
PY
python -m implementation.tokenizer_bytes /workspace/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c --output /workspace/schema-session/vocabulary.json
printf 'READY\n'
