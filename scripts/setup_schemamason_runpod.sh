#!/usr/bin/env bash
# On the authorized existing GPU pod only, AFTER lifecycle guard bootstrap.
# Run from deployed repository root. This does not change the container image.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
export HF_HOME=${HF_HOME:-/workspace/huggingface}
export TOKENIZERS_PARALLELISM=false
setup_dir=${1:?Fresh setup evidence directory required}
mkdir -p "$setup_dir"
test ! -e "$setup_dir/setup.log" || { echo 'Refusing to overwrite setup evidence' >&2; exit 2; }
exec > >(tee "$setup_dir/setup.log") 2>&1
stage() { printf '\nSTAGE %s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage stable-torch
# The prior image's nightly torch failed CUDA initialization. These unused AV
# packages require the incompatible nightly torch and must not be imported.
python -m pip uninstall -y torchvision torchaudio
python -m pip install 'torch==2.9.0' --index-url https://download.pytorch.org/whl/cu128
stage pinned-python-dependencies
python -m pip install 'transformers==4.57.1' 'xgrammar==0.2.8' 'llguidance==1.9.1' \
  'jsonschema==4.25.1' 'accelerate==1.16.0' 'tokenizers==0.22.2' \
  'huggingface-hub==0.36.2' 'sentencepiece==0.2.3' 'safetensors==0.8.0' \
  'apache-tvm-ffi==0.1.16' 'protobuf==7.36.2'
python -m pip freeze > "$setup_dir/pip-freeze.txt"
stage linux-toolchain
apt-get update -qq
apt-get install -y ocaml opam build-essential pkg-config libgmp-dev curl nodejs cmake
if ! opam switch list --short 2>/dev/null | awk '$0 == "default" { found=1 } END { exit !found }'; then
  opam init --disable-sandboxing -y --bare
  opam switch create default ocaml-system -y
fi
opam install --switch=default dune yojson uutf zarith.1.14 uri.4.4.0 -y
opam list --switch=default --installed > "$setup_dir/opam-installed.txt"
stage nlohmann-json-3.12.0
json_tmp=$(mktemp -d /tmp/headroom-json-XXXXXXXX)
curl -fsSL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz -o "$json_tmp/json.tar.xz"
sha256sum "$json_tmp/json.tar.xz" > "$setup_dir/nlohmann-download.sha256"
mkdir "$json_tmp/source"
tar -xf "$json_tmp/json.tar.xz" -C "$json_tmp/source" --strip-components=1
cmake -S "$json_tmp/source" -B "$json_tmp/build" -DJSON_BuildTests=OFF
cmake --install "$json_tmp/build"
stage native-linux-build
# Deployment excludes Mac build caches. Do not run dune clean on the pod mount:
# NFS can retain .nfs files and make its final rmdir fail; dune build is incremental.
opam exec --switch=default -- dune build --root implementation
opam exec --switch=default -- dune runtest --root implementation
cmake -S implementation -B implementation/build-linux -DCMAKE_BUILD_TYPE=Release
cmake --build implementation/build-linux --clean-first -j 8
export SCHEMA_COMPILER="$PWD/implementation/_build/default/compiler/compile.exe"
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
sha256sum "$SCHEMA_COMPILER" "$SCHEMA_RUNTIME" "$(dirname "$SCHEMA_RUNTIME")/mask-server" > "$setup_dir/native-binaries.sha256"
{
  ocaml -version
  opam exec --switch=default -- dune --version
  cmake --version
  c++ --version
  node --version
} > "$setup_dir/toolchain-versions.txt"
nvidia-smi > "$setup_dir/nvidia-smi.txt"
stage cuda-kernel-smoke
python - <<'PY'
import importlib.metadata
import torch
assert torch.__version__ == '2.9.0+cu128', torch.__version__
assert torch.cuda.is_available(), 'CUDA is unavailable'
for device in range(torch.cuda.device_count()):
    with torch.cuda.device(device):
        x = torch.arange(256, device=f'cuda:{device}', dtype=torch.float32)
        assert (x + 1).sum().item() == 32896
        torch.cuda.synchronize(device)
        print('CUDA_KERNEL_PASS', device, torch.cuda.get_device_name(device), flush=True)
for package in ('torch','transformers','xgrammar','llguidance','jsonschema','accelerate'):
    print('PACKAGE', package, importlib.metadata.version(package), flush=True)
import xgrammar
import llguidance.hf
print('DECODER_IMPORT_PASS; run per-model synthetic smoke before measured attempts', flush=True)
PY
stage setup-complete
printf 'Compiler: %s\nRuntime: %s\n' "$SCHEMA_COMPILER" "$SCHEMA_RUNTIME"
printf 'Next: SchemaMason synthetic smoke and telemetry gate before scheduled cells.\n'
