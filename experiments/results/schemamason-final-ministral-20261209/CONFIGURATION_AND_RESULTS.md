# SchemaMason final experiment — December 9, 2026

## Deadline and budget

Hard stop: **1:00 p.m. America/Chicago (Central), December 9, 2026**. Stop sooner at any existing per-pod runtime or spend cap. The deadline is not approval to extend billing. Full completion by the deadline is not yet established.

## Model lineup

- `Qwen/Qwen3-8B` — `b968826d9c46dd6066d109eabc6255188de91218`
- `Qwen/Qwen3-14B` — `40c069824f4251a91eefaf281ebe4c544efd3e18`
- `mistralai/Mistral-7B-Instruct-v0.3` — `c170c708c41dac9275d15a8fff4eca08d52bab71`
- `mistralai/Ministral-8B-Instruct-2410` — `2f494a194c5b980dfb9772cb92d26cbb671fce5a`

Ministral replaces Nemo prospectively. Historical Nemo data and the interrupted four-pod launch remain separate. Qwen3-4B was proposed but not selected.

## Frozen experimental settings

60 revised tasks × 4 models × 4 methods = 960 scheduled cells. Methods: SchemaMason, XGrammar arbitrary-order with jump-forward, strict LLGuidance with forced spans, unconstrained. BF16, strict determinism, greedy decoding, seed 0, reasoning disabled, one attempt per cell, no output repair. SchemaMason hole limit: 4096 tokens including EOS, context headroom: 8 tokens. Fresh document KV; preserved context within each SchemaMason document. Both end-to-end timing windows include request setup: compilation-to-fulfillment and generation from a precompiled artifact. One attempt per cell does not provide repeated-measure performance stability.

One pinned model per independently guarded Secure RunPod GPU. Verify live price, capacity and duplicate runs before provisioning. Use maintained interactive lifecycle tooling and enforce the earlier of 1 p.m., session runtime limit, or remaining budget. Record actual GPU and software per model; compare arms on the same model/GPU.

## Replacement validation

Pinned Ministral config reports `MistralForCausalLM`, BF16, vocabulary 131072, and **32768 max_position_embeddings** with interleaved sliding/full attention. Use the pinned config's limit; do not silently substitute the model card's advertised 128k context. Tokenizer/config download succeeded. Initial admission-profile check returned `CONTEXT_TOKENIZER_PROFILE_UNSUPPORTED`; the new tokenizer fingerprint must be audited before enabling it. Tokenizer/chat framing, attention/cache behavior, masks, request admission and GPU smoke remain to be validated before measured execution. Evidence: `logs/tokenizer-check.json`.

## Results — current status

**No measured results in this replacement cohort yet: 0/960 cells.** Do not interpret this as zero accuracy. No replacement GPU has been launched in this update.

Prior launch: `../schemamason-final-token-20261209/`. All four pods were last confirmed stopped after a Nemo setup failure. Mistral-7B operational GPU smoke passed; synthetic factual check was false and remains visible. The setup cleanup step was removed; restart attempts were blocked by GPU capacity. These smoke results are not final benchmark results.

Raw results will be stored under `raw/`, derived tables/graphs under `analysis/`, and logs under `logs/`. Sync raw GPU artifacts to the Mac and verify them before analysis. Retain rejections, runtime failures, timeouts, and cells not run by the deadline. Report schema-valid, semantic, and joint outcomes per model/method over all scheduled tasks.

## Handoff

Machine-readable configuration: `configuration.json`. Shared status: `../schemamason-runpod-status.md`. Broader correctness gates remain 3/7; this experiment does not constitute formal verification.

## Vista fallback — user authorized

Qwen3-8B and Qwen3-14B may run SchemaMason-only on gh-dev (120 cells total), within two hours and before 1 p.m. Central. Saved baseline outputs/scores remain historical controls, subject to matching configuration. Old RunPod latency is not a matched baseline for new GH measurements; deterministic decoding does not remove hardware effects or guarantee cross-hardware identical outputs. Fresh head-to-head speedups require matched baseline measurements. See `experiments/specs/schemamason_final_qwen_vista/README.md`.

Read-only Vista SSH check failed authentication (publickey/keyboard-interactive); no jobs submitted. Runtime feasibility and queue availability remain unverified. Replacement Ministral CPU scalar/collection adversaries now both pass, including strict context-boundary rejection, after auditing/registering its byte-BPE profile and preserved-context framing. GPU/attention-cache validation remains pending.
