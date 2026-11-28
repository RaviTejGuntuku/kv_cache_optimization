# Remaining-cell continuation (four H100s)

This is a **new current-code cohort**, not a rerun of already attempted cells. Keep the original primary identity and restore the complete original `started/`, `attempts/`, `runs/`, and `vocabularies/` directories into the same logical output ledger. A started marker without a final result means interrupted/unmeasured and must still be skipped. Do not delete markers, change `--phase`, use a new empty output root, or automatically restart failed requests.

## Environment grounded in saved successful runs

All saved `20261127_headroom44_replay/runs/*/*.json` report torch **2.8.0+cu128**, transformers **4.57.1**, xgrammar **0.2.8**, llguidance **1.9.1**, and jsonschema **4.25.1**. Setup logs record accelerate **1.16.0**. The original image's nightly torch failed kernel initialization; the successful run installed stable torch and removed incompatible unused audio/vision packages.

On the approved Linux host, from the repository root:

```bash
python -m pip uninstall -y torchvision torchaudio
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'transformers==4.57.1' 'xgrammar==0.2.8' 'llguidance==1.9.1' 'jsonschema==4.25.1' 'accelerate==1.16.0' 'tokenizers==0.22.2' 'huggingface-hub==0.36.2' 'sentencepiece==0.2.3' 'safetensors==0.8.0' 'apache-tvm-ffi==0.1.16' 'protobuf==7.36.2'
python -m pip freeze > /workspace/continuation-environment.txt
```

These are observed library pins, **not a complete prior environment lock**. Record all newly resolved transitive versions. The GPU kernel smoke must pass before model loading or benchmark execution. Keep existing RunPod lifecycle tooling/guard; these helpers do not provision, resume, stop, or modify billing authority.

## Native Linux build

Do not reuse Mac `_build`/CMake artifacts. Existing maintained setup uses these dependencies; OCaml tool versions were not recorded in replay run metadata, so capture them explicitly for this cohort.

```bash
apt-get update -qq
apt-get install -y ocaml opam build-essential pkg-config libgmp-dev curl nodejs cmake
opam init --disable-sandboxing -y --bare
# Only if default switch does not already exist:
opam switch create default ocaml-system -y
opam install --switch=default dune yojson uutf zarith.1.14 uri.4.4.0 -y
opam list --switch=default --installed > /workspace/continuation-opam.txt
curl -fsSL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz -o /tmp/continuation-json.tar.xz
mkdir -p /tmp/continuation-json-source
tar -xf /tmp/continuation-json.tar.xz -C /tmp/continuation-json-source --strip-components=1
cmake -S /tmp/continuation-json-source -B /tmp/continuation-json-build -DJSON_BuildTests=OFF
cmake --install /tmp/continuation-json-build
opam exec --switch=default -- dune clean --root implementation
opam exec --switch=default -- dune build --root implementation
opam exec --switch=default -- dune runtest --root implementation
cmake -S implementation -B implementation/build-linux -DCMAKE_BUILD_TYPE=Release
cmake --build implementation/build-linux -j 8
export SCHEMA_COMPILER="$PWD/implementation/_build/default/compiler/compile.exe"
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
```

If the deployment omits `.git`, export `SCHEMA_SOURCE_COMMIT` with the exact local deployment commit before launching; source and binary hashes are still independently recorded.

The current patched `implementation/headroom_replay.py`, `headroom_replay_ours.py`, `live_comparison.py`, validation helpers, compiler and runtime must be deployed together. Keep the sealed original `input_snapshot.json` at the runner's default path; its hash is checked. Preserve all four pinned model revisions from `MODEL_REGISTRY`; no latest-model downloads.

## Preflight and launch

First inspect pending IDs without loading models:

```bash
python -m implementation.headroom_replay --model Qwen/Qwen3-8B --output /workspace/headroom-replay --dry-run
```

Repeat for each model. Run the existing synthetic smoke on each GPU with a fresh output path; it is explicitly outside the 880 measured cells:

```bash
CUDA_VISIBLE_DEVICES=0 python -m implementation.gpu.smoke_headroom_replay --model Qwen/Qwen3-8B --output /workspace/continuation-smoke/qwen8.json
```

Then, only within the authorized GPU session:

```bash
bash implementation/gpu/continue_headroom_four.sh /workspace/headroom-replay "$APPROVED_DEADLINE_EPOCH" continuation-current-20261127
```

The launcher verifies package pins, writes a new immutable cohort manifest containing restored ledger hashes, exact pending attempt IDs, current source hashes and Linux binary hashes, then starts one model per GPU. Existing primary attempts are checked again immediately before atomic reservation. A second launch with the same cohort name fails rather than overwriting provenance. This wrapper has **no retry loop** and does not enable the old known-error bypass.

Budgets remain 4,096 reasoning tokens + 4,096 final tokens and 600 seconds per request, original sampling (`temperature=.6`, `top_p=.95`, `top_k=20`), BF16/SDPA and seed protocol. The session safety deadline is separate and reserves 605 seconds before starting another cell. Explicit cohort membership identifies patched-code results; do not pool their timing as if all primary cells used the same compiler/runtime version.

Sync raw results back to the Mac before deriving updated comparison summaries. Verify all original ledger hashes in `continuations/<cohort>/cohort.json` remain unchanged.
