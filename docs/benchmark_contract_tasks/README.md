# Primary development target: benchmark contract tasks v1

**24 original benchmark tasks: 21 contract stress tests, 3 smoke tests.**

This is the main end-to-end development target. The previous [25-schema inventory](../development_suite/README.md) is supplemental structural coverage; the authored shipping/ticket demos are unit/integration examples and do not count toward this task suite.

[Frozen schemas, original tasks and references](tasks.json) · [Earlier no-profile compiler readiness](status.json) · [Latest explicit numeric-profile checkpoint](../numeric_constructor_profile.md)

## Selection

| ID | Original suite/task | Role | Contract being stressed |
|---|---|---|---|
| T01 | benchson `generate_calendar_event_ede388c2` | smoke; completion | Calendar prose extraction; preserve all four facts |
| T02 | mdonigian `eval-005` | smoke; completion | Telemetry entry; numeric values and optional fields |
| T03 | benchson `o12087` | smoke; completion | Three user scores; retain source order and omit unspecified role |
| T04 | benchson `partial-repo-review` | stress; completion | Static refs, array/object oneOf and disjoint dynamic key patterns |
| T05 | mdonigian `eval-032` | stress; completion | Unique integer telemetry tags; regex, enums and bounds |
| T06 | mdonigian `eval-255` | stress; completion | Optional conditional controller; absent guard field still triggers then |
| T07 | mdonigian `eval-323` | stress; completion | Boolean then/else required fields; preserve both branches |
| T08 | mdonigian `eval-401` | stress; completion | Whole-record uniqueness; repeated component code with differing mass remains legal |
| T09 | mdonigian `eval-478` | stress; completion | Unique records with optional nested slope records |
| T10 | mdonigian `eval-113` | stress; completion | Nested monitoring/filtration objects; local required fields and bounds |
| T11 | mdonigian `eval-132` | stress; completion | Geometry and measurement arrays; lengths, nested fields and numeric bounds |
| T12 | mdonigian `eval-415` | stress; completion | FT8 conditional field within regex-heavy radio log |
| T13 | mdonigian `eval-419` | stress; completion | Race-type-dependent checkpoint and nested pigeon records |
| T14 | mdonigian `eval-468` | stress; completion | Field literally named required; nested measurements and exact key semantics |
| T15 | mdonigian `eval-479` | stress; completion | Nested finds/coordinates; field named type is ordinary data |
| T16 | mdonigian `eval-481` | stress; completion | Sensor calibration and reading arrays; type/required property names |
| T17 | mdonigian `eval-484` | stress; completion | Nested sample events and arrays; keyword-like property names |
| T18 | mdonigian `eval-487` | stress; completion | Nested cellar configuration/tests; closed objects and keyword-like names |
| T19 | mdonigian `eval-205` | stress; completion | Seed-accession extraction with nested batches, arrays and bounded values |
| T20 | mdonigian `eval-476` | stress; UNSUPPORTED_COMBINATION | Reject unique records containing array-valued treatment history |
| T21 | mdonigian `eval-346` | stress; INVALID_SCHEMA | Reject legacy tuple syntax with no legacy dialect declaration |
| T22 | benchson `chrome-extension-locales-messages` | stress; UNSUPPORTED_COMBINATION | Reject lookaround syntax in the initial regex adapter |
| T23 | benchson `avro-avsc` | stress; UNSUPPORTED_COMBINATION | Reject unsupported choice/negation interactions, not recursion merely by itself |
| T24 | benchson `clasp` | stress; MISSING_DEPENDENCY | Missing static dependency bundle must fail before model calls |

## What is actually frozen

- Full **unchanged** schema, original prompt/description, upstream record and reference output, with hashes. No object closure added, no dropped branches and no substitute authored semantic task.
- 19 target completions and five expected compile-time errors. Rejecting a target-completion case is not a pass. A schema with valid instances may still correctly be rejected as outside our supported fragment.
- 77 full-instance oracle probes attached to the 19 completion tasks, including invalid mutations and legal alternatives. These are labeled authored probes, not extra original tasks, and a schema-valid alternative need not answer the original semantic prompt.
- Benchson retains create-by-description tasks. mdonigian retains its original extraction, contextual, direct or minimal prompt. Some originals are conformance-only; their reference is a witness, not a unique semantic answer.
- These two cached sources supply complete prompts and references. ExtractBench and the other schema corpora remain supplemental until their original task/source/evaluation packaging is available. We do not pad this set with schema-only entries.
- Expected failure tasks retain original prompts but must fail before invoking the model. `clasp` uses an explicitly empty external registry; no network fetching can conceal the packaging failure.

## Required execution checks

For every supported task, test the original semantic request and source against the original schema. Validate final output independently, then apply task-specific evidence checks; do not replace semantic scoring with schema validity or blind reference equality. Contextual prompts permitting invented realistic details require a rubric.

For stress tasks, activate the stated fields/branches in contract probes: do not pass by omitting optional complex fields. Check both legal alternatives and illegal candidates. Preserve distinctions between absent, null, empty collections, equal records and records sharing one field. In particular, `eval-255` must not treat an absent controller as a false guard.

Add named per-task limit/transport variants during implementation: exact-fit budget, one-byte-short feasible boundary, exhausted value capacity, truncation, explicit failure and stale response. These are additional checks on the same 24 tasks, not extra benchmark rows. Semantic source removal variants must remove all copies of the fact, including embedded prompt text; do not claim missing evidence from a still-answerable request.

## Promotion and comparison

- First priority: zero invalid successes, correct expected-error classes, no dropped feasible alternatives and no hidden retries. All pending constructors stay visible.
- Then semantic task completion; wrong-but-schema-valid output and false abstention are failures. Never count all errors as conformance success.
- Then total cost: compilation, masks, prompts/prefill, decoding, latency and throughput. Compare pinned XGrammar, llguidance and JSONformer runs on unchanged schemas and identical source information; rewrites are a separate condition.
- The set is intentionally tuned against, not held out. Broader evaluation must remain separate.

## Latest numeric-profile checkpoint

With the explicit profile of 16 significant digits and decimal orders −12…12,
**15/19 generation schemas compile**, and all five expected rejection cases
still return the intended error. All 15 reference documents can be replayed
through the native runtime by a scripted filler; this is reachability, not model
accuracy. T04, T05, T08 and T09 remain blocked; T18 now compiles after the whitespace-class implementation. See the
[frozen compilation measurements](../../experiments/results/pilot_20261125_numeric_profile/whitespace-frozen-readiness.json).

The completed two-task GPU pilot passed T14 with 44 model tokens versus 88 for
all four baselines. T19 failed in our learned handoff (a wrong batch year followed
by a repeated declared key); all four baselines passed. The runtime returned an
error rather than a schema-invalid success. See the
[complete pilot and caveats](../../experiments/results/pilot_20261125_numeric_profile/README.md).
Prompt ablations are separate development evidence and do not replace that result.

## Earlier scripted status (without numeric profile)

T01, T02, T03, T06 and T07 now compile and pass [scripted CPU integration](execution.json) on its **unchanged** schema and original description. T01 extracts the conference date, location, time and title; the fifth hole permits extra fields (the fixture answers `{}`). The reference is checked after execution and is never placed in prompt packets. Exact-fit budget and explicit model-refusal variants also pass. `format` remains annotation-only, as frozen in the suite.

T02 replays the telemetry witness including optional numeric fields. T07 replays the spores conditional, but its source supplies no count or richness: its upstream reference is **not** a grounded semantic answer. An additional scripted `EVIDENCE_MISSING` test verifies atomic failure at the required count hole.

T06 runs its original cheese-maturation extraction. Additional conformance probes on the unchanged schema distinguish absent/false/true controllers; absence still requires lineage. T07 also exercises its else branch as a conformance alternative, not an answer to the original prompt.

T03 runs the unchanged user-score extraction: the model fixture chooses three items, retains source order, and omits the unspecified role for the third user. The compiler preserves the upstream `self` metadata as an annotation; `additionalProperties` at the array level correctly imposes no object constraint.

Current readiness is **6/19 generation schemas compiled**, **13/19 pending** (12 construction gaps and one unsupported legacy-dialect case), plus **5/5 expected rejection cases handled correctly**. Integrity checks verify all 24 frozen records and 77 validator probes. Correct expected errors are not generation successes.

The saved Qwen3-8B, reasoning-off, 2048-token comparison produced schema-valid outputs on **4/19** tasks with our native masks, **19/19** with fixed-order XGrammar, and **11/19** with strict llguidance (eight compiler rejections). Our unmasked-hole adapter also completed 4/19; it is not a plain whole-document baseline. See [the implementation checkpoint](../implementation_checkpoint_20261125.md) for raw-artifact references, semantic scores, and follow-up experiments. The broader stress-task implementation target remains unfinished.

The [separate targeted suite](../targeted_contract_stress/README.md) isolates specific enforcement gaps and budget-completion behavior. Its selected counterexamples must not replace this original suite or be presented as representative benchmark coverage. The typed OCaml refactor preserves these coverage results.

Reproduce fixture verification and the compiler readiness report:

```sh
.venv-structured-gen/bin/python implementation/tests/check_contract_tasks.py --output docs/benchmark_contract_tasks/status.json
```

## Masked CPU handoff checkpoint

[T03 persistent-mask trace](masked_cpu.json): all 12 holes now pass through native mask sessions using the pinned Qwen3-4B tokenizer and scripted answers. Profiles compile before the first answer token. This does not change the 5/24 task coverage count or establish LLM semantic accuracy. Generator execution still uses replay; serving integration and full failure framing remain pending.

### Failure-label correction (2026-11-25)

T22 was previously described as a key-rule overlap. Its displayed patterns belong to different object scopes; that description did not establish an overlap. The unchanged schema is outside the selected initial adapter because its outer key pattern uses negative lookahead. The expected `UNSUPPORTED_COMBINATION` code is unchanged. This is an engineering syntax boundary, not a claim that lookahead is nonregular.

### T12 numeric-constructor GPU checkpoint

The original mdonigian eval-415 radio-contact task now completes with v14. Pinned Qwen3-8B, reasoning off, 2,048-token budget, no retries: ours used 93 model tokens; plain and both XGrammar modes used 173. All four outputs independently passed schema validation and the source-fact rubric. Strict llguidance rejected `if`/`then`. This adds one real contextual-task success; it does not replace the unfinished original-suite sweep or establish a latency advantage.

[Raw run](../../experiments/results/pilot_20261125_numeric/t12-8b-2048.json) · [Independent analysis](../../experiments/analysis/pilot_20261125_numeric/t12-8b-2048.json).
