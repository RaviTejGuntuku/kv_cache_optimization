# SchemaMason diagnosis and next steps

**Completion contract not yet established.** See completion-contract-audit.json for the current audit.

## P0 — Acceptance must guarantee bounded, schema-conformant completion

**Evidence:** Original SchemaMason outcomes: 227 conformant documents, four compiler rejections, eight context exhaustions, one timeout. Zero invalid completed documents is insufficient: the original runner did not establish whole-request context admission.

**Action:** Require a request-specific all-path certificate before acceptance, covering the exact schema, tokenizer, unchanged v3 prompts, source/history, hole bounds and context window. Audit feasibility preservation and finite progress under every permitted model choice. Validate the actual serialized JSON. Keep runtime failures and external interruptions visible.

**Acceptance:** Every admitted execution returns schema-conformant JSON within certified token/context limits under explicit backend-progress assumptions. Conservative pre-admission refusals are reported separately. Tests are regression evidence, not a formal proof. A hard wall-clock promise additionally needs a valid execution-time bound.

**Status:** Contract is NOT established. Serialized-output validation fixed; 41 targeted CPU tests passed. V3 admission and the eight-case corrected rerun remain outstanding. No new GPU session launched.

## P1 — Repair the bypassed context admission without changing frozen prompts

**Evidence:** The comparison omitted context_mode, bypassing ContextAdmission. Its existing certificate applies to short questions and refuses template bundles. The Mistral timeout completed 252 answers and was producing answer 253 at the cutoff.

**Action:** Derive and verify the context envelope for the actual deterministic-local-v3 renderer. Do not silently switch to short prompts, truncate history, reduce policy limits, or relabel runtime failures as rejections. Investigate the timeout alongside the admission audit.

**Acceptance:** Admission precedes native generation and every model call. Prove all reachable prompt/answer paths fit, including literal menus, acknowledgments and dynamic keys; check boundaries and adversarial continuations. Preserve original raw outcomes and identify any eight-case overlay explicitly.

**Status:** Root cause confirmed in code. No corrected rerun has occurred; the original eight context failures and timeout remain in all plots.

## P1 — Profile and reduce the host mask path

**Evidence:** On conformant Qwen3-8B tasks, mean host-mask time is 8.49 s versus 6.11 s of GPU decode events. On Qwen3-14B it is 6.64 s versus 5.96 s. These overlap and must not be summed. LocalAnswerEngine sends a mask request, receives a full allowed-token array, builds a device tensor, and copies the mask back for a Python-list fingerprint each step.

**Action:** Split native mask computation, JSON/IPC, host-to-device transfer, GPU synchronization, probability measurement, and fingerprint serialization into separate timers. Prototype compact bitsets or allowed-token IDs, cached device masks for identical states, and byte-buffer hashing instead of Python boolean lists. Keep effective masks and diagnostics exact.

**Acceptance:** Mask equivalence and identical greedy tokens on deterministic regression traces; preserve removed-mass accounting and EOS behavior. Then measure end-to-end paired latency and validity on held-out tasks, including instrumentation-on/off conditions. A local microbenchmark alone is not a GPU speedup claim.

**Status:** Implemented compact bitset transport for local and fieldwise native masks, host-side diagnostics, and removal of scalar-mask copies/repeated reductions. Native build and 46 targeted tests passed. CPU transport microbenchmark records 767720→32818 bytes and 6.37→0.10 ms at 131072 entries. This excludes native computation/encoding, IPC and GPU; end-to-end GPU validation remains outstanding. Prompts and effective masks are preserved.

## P2 — Reduce artifact preparation without changing the comparison silently

**Evidence:** SchemaMason mean pre-artifact wall time is 3.24–6.20 s on conformant tasks. Qwen3-8B averages 1.66 s compile time and 3.11 s mask preparation; these are components inside preparation, not extra wall time.

**Action:** Profile compiler launch, native linking/loading, vocabulary indexing, and mask initialization. Reuse immutable work where semantics permit. Benchmark fresh per-request compilation and cached-artifact serving as separate regimes, applying the same cache policy to every baseline.

**Acceptance:** Same schema acceptance and output behavior, lower directly measured request latency in the declared regime, cache keys include schema/tokenizer/policy versions, and explicit cache miss/hit results. Do not remove only SchemaMason setup from a fresh-compilation comparison.

**Status:** Stage measurements are available today. Implementation and paired GPU validation remain future work.

## P2 — Explain baseline schema failures with their actual configuration

**Evidence:** XGrammar has 20 schema-invalid documents and two duplicate-key parse failures; affected keyword counts overlap (required: 10 cells, oneOf: 11, anyOf: 2). The run used any_order=True and strict_mode=False. Strict llguidance rejected 27 schemas/model: 18 conditional schemas, six uniqueItems schemas, and three oneOf schemas.

**Action:** Keep relaxed translation failures separate from strict compiler rejections. Preserve examples and compiler messages. For a future supported-subset comparison, explicitly test strict translation options on all methods and report the common accepted schema cohort alongside full-suite coverage. Verify current baseline versions before any claim about latest state of the art.

**Acceptance:** Every failure has original schema, output, validator keyword/path, and compiler configuration. No approximation is called exact support; no supported-subset speed comparison hides rejected schemas.

**Status:** Completed today: independent errors, all rejection messages, and interactive evidence for every cell are published.

## P2 — Treat memory, semantic quality, and repetition as separate objectives

**Evidence:** Nine Qwen3-14B runtime errors are GPU OOM across three whole-document tasks and three baselines. SchemaMason conformance does not imply factual accuracy. Some timeout traces repeat keys or whitespace; one has 10,043 consecutive whitespace characters.

**Action:** Inspect whole-document prefill memory allocation separately from grammar behavior. Audit missing source facts and optional-field selection without feeding references into prompts. Retain repetition diagnostics and distinguish them from useful long generation. Use a predeclared held-out evaluation before adopting prompt or policy changes.

**Acceptance:** Report conformance, accepted-schema coverage, completion, factual accuracy, memory, and paired latency separately. Establish improvements on the same model/task/hardware settings with no retries or output repair, and preserve all failure denominators.

**Status:** Failure classes and raw evidence are available today. OOM mitigation and semantic improvements require separate implementation and validation.

