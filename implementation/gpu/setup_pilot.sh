#!/usr/bin/env bash
# Run only on the approved Linux GPU pod, from the repository root.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
export HF_HOME=/workspace/huggingface
printf 'STAGE dependencies\n'
apt-get update -qq
apt-get install -y ocaml opam build-essential pkg-config libgmp-dev curl nodejs
python -m pip install 'transformers==4.57.1' 'xgrammar==0.2.8' 'llguidance==1.9.1' 'jsonschema==4.25.1' 'jsonformer==0.12.0' accelerate requests cmake
printf 'STAGE compiler toolchain\n'
if [[ ! -d /root/.opam/default ]]; then
  opam init --disable-sandboxing -y --bare
  opam switch create default ocaml-system -y
fi
opam install --switch=default dune yojson uutf zarith.1.14 uri.4.4.0 -y
printf 'STAGE C++ dependency\n'
curl -fsSL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz -o /tmp/schema-json.tar.xz
mkdir -p /tmp/schema-json-source
tar -xf /tmp/schema-json.tar.xz -C /tmp/schema-json-source --strip-components=1
cmake -S /tmp/schema-json-source -B /tmp/schema-json-build -DJSON_BuildTests=OFF
cmake --install /tmp/schema-json-build
printf 'STAGE native builds\n'
# The synced Dune cache is a Mac build artifact; rebuild for Linux.
opam exec --switch=default -- dune clean --root implementation
opam exec --switch=default -- dune build --root implementation
opam exec --switch=default -- dune runtest --root implementation
cmake -S implementation -B implementation/build-linux -DCMAKE_BUILD_TYPE=Release
cmake --build implementation/build-linux -j 8
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
printf 'STAGE CPU regression tests on GPU host\n'
python -m unittest discover -s implementation/tests -v
printf 'STAGE model download\n'
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ.get('SCHEMA_MODEL','Qwen/Qwen3-4B'),revision=os.environ.get('SCHEMA_MODEL_REVISION','1cfa9a7208912126459214e8b04321603b3df60c'))
PY
printf 'READY\n'
