# November 26 implementation checkpoint

This is a deliberately selected development set, not an estimate of benchmark-wide performance. The 15 unchanged schemas include historical post-compilation failures and controls. Task provenance is explicit in `experiments/specs/mvp_first_results_15.json`; some task prompts are authored. Historical models and prompts differed, so these are new measurements, not exact reproductions.

## Complete 15-task GPU result (2,048 generated tokens per document)

All 75 task/system rows are complete and independently revalidated after syncing to the Mac. See [the per-task comparison and cost diagnostics](comparison.md).

| System | Valid | Invalid | Budget exhausted | Compile rejection |
|---|---:|---:|---:|---:|
| Ours | 15 | 0 | 0 | 0 |
| Plain | 13 | 1 | 1 | 0 |
| XGrammar fixed order | 12 | 1 | 2 | 0 |
| XGrammar arbitrary order | 13 | 1 | 1 | 0 |
| llguidance strict | 7 | 0 | 2 | 6 |

The post-compilation separating cases are stress-35 (pattern violation from both XGrammar modes), stress-12 (budget exhaustion for plain and both XGrammar modes), D13 (llguidance budget exhaustion), and control-03 (fixed-order XGrammar and llguidance budget exhaustion; arbitrary-order XGrammar succeeds). All four yield valid documents with our system in this run.

Our adapter has an additional 256-token limit per hole, 128-hole limit, and 8,192-byte document limit. Deterministic JSON bytes do not consume model-generated tokens. The initial failed 512-token run and prompt revision remain documented below. A separately labeled four-task baseline-brevity ablation tests sensitivity to asking for concise output; it does not replace this main result.

A subsequent optimization reduces mask preparation substantially; see the paired measurements below. These selected runs do not prove general soundness/completion or establish a serving-throughput advantage.

## First GPU pilot (512 generated tokens per document)

Qwen3-4B, pinned revision, greedy decoding, reasoning off, no retries. Same RTX 4090 and model for all systems. XGrammar 0.2.8; llguidance 1.9.1 with strict oneOf handling. Source hashes, binary hashes, limits, and full outputs are in each raw report.

| Task | Ours, initial | Ours, revised questions | Plain | XGrammar fixed order | XGrammar any order | llguidance |
|---|---|---|---|---|---|---|
| D13 progress record | Hole limit | Valid | Valid | Valid | Valid | Token budget exhausted |
| control-04 shape | Valid | Valid | Valid | Valid | Valid | Valid |
| stress-35 PII enrichment | Valid | Valid | Invalid | Invalid | Invalid | Compile rejection: oneOf |

The revised pilot changes only reusable conformance-hole questions and preserves runtime role metadata in the prompt packet. No task-specific answers, schemas, masks, or budgets changed. Baselines were rerun unchanged. Both raw pilots are retained under `gpu/`, with independent revalidation reports.

**Concrete separation:** stress-35 XGrammar outputs violate the string pattern at `/parameters/pii/1/json/schemaCriterion`; plain decoding additionally places `strategy` outside `parameters` and emits forbidden properties. See `gpu/pilot-validation-errors.json`. Do not attribute this observed XGrammar violation to its oneOf warning: the actual violated assertion is `pattern`.

**Known weakness:** the revised D13 output conforms but omits the requested builder name and slightly changes numeric values. Semantic quality is not scored as successful. The first pilot's hole-limit failure remains a real observed completion failure. Bounded failure is not successful generation.

The larger 15-task run uses 2,048 tokens and is a separate experiment. Serial Transformers timing includes cold setup and is not serving throughput.

## Compiler and runtime verification

- HTTP spelling of the 2020-12 dialect URI now shares the existing 2020-12 implementation; original source schemas are retained.
- Isolated conditional wrappers and independent root/wrapped conditional blocks reach the existing partitioner. Interacting controllers remain restricted.
- `not: {}` is normalized to false rather than treated as a constructible property.
- Full automaton hash keys remove pathological hash collisions without changing accepted languages.
- Eight previously rejected whole benchmark schemas compiled after the HTTP/conditional fixes (`constructor_rechecks.json`). Two other cases advanced to different blockers, not acceptance.
- 516 tests passed for the conditional checkpoint; 37 focused tests passed after the subsequent hash optimization. Prompt changes passed 13 tests.
- All 15 GPU tasks compiled, with 55/55 valid/invalid CPU probes agreeing (`preflight15.json`). Those probes use oracle-assisted branch selection: they test reachability, not exhaustive mask enforcement or compiler soundness.
- GPU binaries were frozen before the later conditional/hash changes; raw hashes identify exactly what was measured. Do not claim the GPU run tests those later changes.

Remaining combination and slow-schema rechecks are recorded incrementally in JSONL files. They use no automatic compilation timeout. Compilation success is separate from token-mask construction cost, runtime completion, and conformance.

## Disposition of the 42 formerly unclassified cases

All 42 were recompiled with the local conditional/hash checkpoint and inspected against source schemas. `combination_disposition.json` records the exact old/new diagnostics and a case-level explanation:

| Disposition of first blocker | Schemas |
|---|---:|
| Selected conservative scope boundary | 29 |
| Implementation/normalization gap | 6 |
| Deferred constructor or combination | 3 |
| Locally contradictory object scope | 3 |
| Now compiles | 1 |

The additional whole-schema acceptance is `JsonSchemaStore/shopware-project-schema`, separate from the eight in `constructor_rechecks.json`. The six implementation gaps include redundant conditional consequences, nested consequence intersection, a standard vocabulary declaration, and a redundant sibling on a recursive choice. This classification does not claim that resolving a first blocker resolves the whole schema, or that a contradictory optional subschema makes the whole document unsatisfiable.

## Post-run token-mask optimization

The 15-task GPU comparison predates this change. `TableDfaMask` now computes the lexicographically shortest completion cost `(tokens including EOS, bytes)`. Once a byte budget reaches the minimum bytes needed for a globally minimum-token completion, the exact distance cannot improve. The byte-budget dynamic program is therefore needed only below that threshold. This changes preparation work, not the allowed token language.

All 519 local regression tests pass, including the focused/exhaustive mask checks. The same 25 focused checks also pass on the replacement Linux GPU host. A single local CPU comparison, using Release builds, the same Qwen vocabulary, the stress-35 regex, and a 7,959-byte limit, measured **64.80 s before / 10.11 s after**. Four token/byte-budget mask snapshots were identical. See `mask_preparation_cpu.json`. This CPU measurement is separate from the paired GPU experiment below.

## Completed follow-up GPU results

The optimized system again produced **15/15 valid documents**, with every generated value and hole response identical to the original run. See [optimized results](optimized-comparison.md).

Same replacement RTX 4090, frozen compiler/runtime and model, changing only the mask-server binary:

| Task | Before cold total | After cold total | Speedup |
|---|---:|---:|---:|
| D13 | 5.41 s | 5.46 s | 0.99× |
| stress-35 | 173.33 s | 26.00 s | 6.67× |
| stress-12 | 90.05 s | 82.42 s | 1.09× |

Single samples, different task order; not warm serving throughput. [Paired details](mask_optimization_comparison.md). Lazy preparation remains a serving integration opportunity.

**Prompt control changes the interpretation:** with explicit brevity instructions, both XGrammar modes pass all four follow-up tasks. Plain passes 2/4; llguidance passes 1/4, rejects two schemas, and still exhausts the budget on D13. Thus the original generation advantage over XGrammar is prompt-sensitive. [Complete 16-row control](brevity-control-complete.md).

**Enforcement remains distinct from model success:** replaying the frozen probes against XGrammar 0.2.8's actual next-token bitmask, checking every token including EOS and requiring termination, admits 13/38 invalid examples. It also admits 16/17 valid serializations; rejecting one serialization does not prove the instance cannot be generated another way. The invalid examples include required-field omissions and duplicate items. These are selected counterexamples, not population rates. [Probe details with validation errors](xgrammar_probe_admission.json).

A separate diagnostic isolates stress-35's observed pattern violation: XGrammar admits it in the whole schema and extracted item schema, but rejects it under the standalone scalar pattern. The valid counterpart is admitted in all three contexts. This uses matcher string replay; the original invalid whole document was actually generated under token masks on the GPU. Our standalone scalar DFA rejects that invalid value. [Diagnostic variants](pattern_context_probe.json). This is not a paired proof over all 38 invalid probes.

## Session completion and remaining work

All replacement GPU artifacts were synced and verified locally before stopping pod `9fsaomsmkdp0uq`. The lifecycle guard remains enabled. The original stopped pod's disk is retained because the last optional control rows were not synced before its guard stopped it; the entire four-task control was rerun on the replacement, so the reported control is complete. No further GPU session is needed for these results.

Seven slow compilation rechecks completed. One further case was manually interrupted after roughly 19 minutes and a 6.2 GB footprint under host memory pressure; it remains unresolved, with its schema and CPU sample saved. Six later cases were not started (`slow_recheck_status.json`). No interrupted attempt is relabeled a rejection.

The compiler is not finished: the implementation/normalization gaps and deferred combinations above remain, alongside unresolved slow cases. Next steps are closing those documented gaps, preparing/caching masks ahead of requests, and running a broader frozen evaluation. These results establish a working development checkpoint, not complete benchmark coverage or formal verification.
