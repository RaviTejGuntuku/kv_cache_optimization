# First live-model pilot

Scope: validate the compiler → question → SGLang → native local mask → generator
handoff on **unchanged T03** (three user scores extracted from prose). This is an
integration smoke test, not the full 24-task evaluation or a performance result.

## CPU evidence and remaining GPU check

| Gate | Current evidence |
|---|---|
| Original task/schema preserved | Frozen corpus hashes and 77 independent instance probes |
| Model receives source, schema and reusable questions | Provider tests; reference output is used only after generation |
| Native masks accept the actual tokenizer | Pinned Qwen tokenizer checks; 12 scripted masked T03 holes |
| Persistent masks, stable request identity | Session generation/position checks; cancellation and interleaving tests |
| Logit application | CPU tensors: correct row masks after reordering, duplicate callbacks do not advance state, allowed logits unchanged |
| Completion limits | Per-hole EOS-aware masks; 64 tokens including EOS, 8192 document bytes, 128-hole execution limit |
| Semantic failures distinguished | Empty-array response is schema-valid but fails the T03 reference check; backend and hole-limit failures expose no success value |
| Actual SGLang callback/lifecycle on CUDA | **Not tested: this is the next GPU-dependent check** |

The SGLang hook was implemented against inspected revision
`8b122e2e5b46e417d9d233a2cd9b61ebc465708f`:
[custom processor interface](https://github.com/sgl-project/sglang/blob/8b122e2e5b46e417d9d233a2cd9b61ebc465708f/python/sglang/srt/sampling/custom_logit_processor.py),
[request grouping](https://github.com/sgl-project/sglang/blob/8b122e2e5b46e417d9d233a2cd9b61ebc465708f/python/sglang/srt/sampling/sampling_batch_info.py).
It uses `custom_param_list` and the engine-provided `__req__.output_ids`; it does not
associate native state with batch row numbers. Actual engine compatibility remains
unproven until the pilot. If the provided image has another revision, inspect that
interface and record the version before running.

## Requested resources

One NVIDIA GPU with at least **24 GB VRAM**, single GPU/process topology for this
pilot, and a **maximum one-hour session** including setup/diagnostics. This is a
conservative requested capacity, not a measured memory requirement. No instance
has been provisioned and no GPU cost has been incurred by this work. The user builds
and publishes container images; a billed RunPod launch requires approval of that
specific session and its current price. Keep the lifecycle guard enabled.

Use Qwen/Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`.
Disable thinking, speculative decoding, overlap scheduling and CUDA graphs initially.
Run one request at a time first; increase to two only after the serial pilot passes.
Do not infer speedups from this correctness-oriented adapter.

## Prepare on the GPU host (before inference)

Build the OCaml compiler and C++ binaries for Linux; do not copy the Mac binaries.
Requirements are listed in `implementation/README.md`. The SGLang environment must
also import requests, jsonschema, transformers and this repository's Python modules.
Use the pinned tokenizer files and verify their recorded hashes.

```sh
opam exec -- dune build --root implementation
cmake -S implementation -B implementation/build -DCMAKE_BUILD_TYPE=Release
cmake --build implementation/build
python -m unittest discover -s implementation/tests -v
python -m implementation.tokenizer_bytes implementation/build/tokenizers/qwen3-4b --output implementation/build/tokenizers/qwen3-4b/bytes.json
python -m implementation.live_pilot --directory implementation/build/live-pilot --vocabulary implementation/build/tokenizers/qwen3-4b/bytes.json
```

Preparation compiles the original schema and writes the four mask-profile specs;
profiles are built in each worker before decoding begins. Paths in the generated
config are host-specific, so regenerate it on the GPU host. There is no model
inference or provisioning in the preparation command.

## Launch and run (only in the authorized session)

From the repository root, with the inspected SGLang version installed:

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export SCHEMA_MASK_CONFIG="$PWD/implementation/build/live-pilot/mask_config.json"
python -m sglang.launch_server --model-path Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --tp-size 1 --enable-custom-logit-processor --disable-overlap-schedule --disable-cuda-graph --max-running-requests 1 --context-length 8192 --host 127.0.0.1 --port 30000
```

In another shell in that environment:

```sh
python -m implementation.live_pilot --directory implementation/build/live-pilot --vocabulary implementation/build/tokenizers/qwen3-4b/bytes.json --tokenizer implementation/build/tokenizers/qwen3-4b --server http://127.0.0.1:30000 --run
```

Capture server logs, package/GPU versions, `live_result.json` and
`retained_mass.jsonl`. The driver uses greedy sampling, rejects length termination,
validates the final document, and separately compares T03's factual output to its
reference. It does not feed reference answers to the model or retry failures.
Retained mass is measured before masking; logging synchronizes tensors and adds
latency, so these timings are not performance claims. Sync raw artifacts to the Mac
before analysis. Stop the authorized session after the pilot or its time limit.

## Explicit remaining limitations

- Full schema support is incomplete: only 5/24 development tasks currently compile
  and pass scripted integration. The pilot does not change that count by itself.
- Integer, length-constrained string and extra-JSON masks are pending.
- Semantic abstention / mid-answer failure frames are not yet mask-integrated. T03
  has source evidence for its requested values; this pilot is not an abstention eval.
- The generator still replays answers. Native mask sessions are persistent, but
  JSON IPC and Python logit application are correctness scaffolding.
- Reasoning, speculative rewinds, multi-GPU topology, native batch masks and baseline
  comparisons remain separate follow-up work. A wrong schema-valid answer is a
  semantic failure, not a success rescued by validation.
