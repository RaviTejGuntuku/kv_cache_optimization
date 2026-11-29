# Compiler–generator implementation

The typed OCaml compiler produces versioned generation artifacts for a C++
generator and native value-token masks. The live driver retains one native
execution stack per document. GPU development comparisons and an interactive
workbench exist; the full target feature profile and production serving
integration remain unfinished. See the evidence and boundaries below.

## Build and test

Dependencies: OCaml, Dune, Yojson, Uutf, Zarith (GMP), Uri, CMake, C++20, nlohmann-json, and Python jsonschema.
The initial local run used OCaml 5.4.1, Dune 3.24.2, Yojson 3.0.0 and
nlohmann-json 3.12.0. Use your chosen opam switch explicitly; no global switch change
is required. Commands from the repository root:

```sh
opam exec --switch=default -- dune build --root implementation
opam exec --switch=default -- dune runtest --root implementation
cmake -S implementation -B implementation/build -DCMAKE_BUILD_TYPE=Debug
cmake --build implementation/build
.venv-structured-gen/bin/python -m unittest discover -s implementation/tests -v
.venv-structured-gen/bin/python implementation/tests/corpus_status.py --output docs/development_suite/cpu_status.json
```

For address/undefined-behavior checks:

```sh
cmake -S implementation -B implementation/build-sanitized -DENABLE_SANITIZERS=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build implementation/build-sanitized
SCHEMA_RUNTIME="$PWD/implementation/build-sanitized/schema-runtime" .venv-structured-gen/bin/python -m unittest discover -s implementation/tests -v
```

## Reusing schemas and prepared masks

The Python compilation adapter now caches successful artifacts in process memory.
The LRU holds at most 128 entries / 64 MiB of serialized keys and artifacts.
Keys include exact schema bytes (including property order and dialect), compiler
binary content, and all numeric/generation-limit arguments. Every returned plan
is isolated from mutations by callers. Failed compilations are not cached.
`COMPILED_SCHEMA_CACHE.info()` exposes hits, misses, bypasses, evictions and size;
`.clear()` resets it. `compile_schema(..., use_cache=False)` or the cache's
`.disabled()` context bypasses reads and writes for cold measurements.

The native mask server retains up to 32 immutable prepared domains by complete
specification. Vocabulary and binary identity are fixed by the server process.
`mask-server VOCABULARY_JSON CACHE_ENTRIES` changes this retention limit (`0`
disables it). `compile` reports `cache_hit`; `cache_stats` reports counters.
Dropping an alias or evicting a retained domain does not invalidate live sessions.
Each session retains its own position, remaining budgets and excluded values.
This is an entry bound, not a global memory bound: live aliases and sessions can
retain additional domains. The comparison adapter also bounds its domain aliases
with a 32-entry LRU and reports its counters per request.

Caches are process-local; persistent disk caching and production serving cache
management remain future work. Ordinary native session starts already reuse base
completion tables. Caching does not remove first-time domain preparation, model
prefill, or per-request exclusion work.

The comparison harness defaults to `--schema-cache off` to preserve compilation
in its original per-request timing. `--schema-cache shared` enables reuse; report
actual hits rather than labeling a first encounter warm. Mask-domain reuse is
separate and its counters are also recorded. For baseline reuse, `--baseline-cache shared` leases compiled XGrammar/llguidance
matchers exclusively and resets their mutable state before reuse. The tokenizer,
vocabulary size, schema and engine configuration distinguish cache entries.
`--repeats N` records independent trials (not retries), with repetition indices
and before/after cache counters. `--mask-cache off` rebuilds native mask state
inside each of our timed requests; the default `shared` retains domains.
First encounter and later repetitions must be reported separately; use
`experiments/analysis/warm_comparison_report.py` to retain every trial and
independently validate successes rather than overwriting repeated task IDs.

Generation limits are now explicit CLI options, with previous defaults retained:
`--max-tokens 2048 --max-hole-tokens 256 --max-output-bytes 8192 --max-holes 128
--max-context 16384`. Reasoning retains a default 2048-token hole cap unless
explicitly overridden. A planned generous-budget experiment can instead specify
`--max-tokens 8192 --max-hole-tokens 1024 --max-output-bytes 32768 --max-context
32768`. These settings are recorded in results; changing them is a new experiment,
not a reinterpretation of the saved 2048-token run. The prepared GPU sequence is
`implementation/gpu/run_warm_comparison.sh pilot`, then `full`, then `local`.
The last run uses experimental `--conformance-context local`, which omits the
full document schema from prompts while retaining request/source and local
constraints. It is a prompt ablation, not proven semantic-preserving pruning. Prompt plus reserved output
must fit the context allowance; inputs are never silently truncated.

## Implemented boundaries

The current constructor set includes:

- Native Draft 2020-12 and a checked shared Draft-07 subset.
- Exact JSON `enum`/`const`, including structured literals and arbitrary-precision
  decimal equality; supported assertions filter these finite candidates AOT.
- Numeric bounds and `multipleOf` within declared numeric representation limits;
  exact lexical transport avoids binary floating-point coercion.
- String lengths, the implemented DFA regex subset, and supported distinct-string domains.
- Required/optional object properties, typed additional values, undeclared required
  keys, field dependencies, and supported finite-controller conditional rules.
- Homogeneous arrays, positional tuples, finite matching/uniqueness constraints,
  and supported distinct scalar/record domains. Completion space is reserved
  for remaining items and enclosing JSON punctuation.
- Independent applicators, proved type-disjoint `oneOf`, field-presence alternatives,
  and exact finite intersections. Prohibited same-instance composition is rejected.
- Document-local static pointers and root-resource anchors, including escaped
  fragments; unsupported nested resource crossings are rejected.
- Disjoint closed pattern dictionaries, annotations, and bounded unrestricted JSON.

These constructors are **not the entire target profile**. General nonfinite
conjunction merges, richer interacting conditional consequences, mixed object-key
constraints, nonfinite matching domains, recursive/static resource support and
other pending combinations still return explicit errors. Dynamic references and
other selected policy exclusions remain rejected. Passing a development suite
is not proof of complete JSON Schema support.

See the [measured checkpoint](../docs/implementation_checkpoint_20261125.md),
[finite literal reductions](../docs/finite_json_literals.md),
[positional arrays](../docs/positional_array_constructor.md), and
[persistent execution](../docs/persistent_runtime_execution.md) for boundaries
and evidence. Format/content annotation handling does not claim format-assertion
or embedded-content validation.

## Artifact and runtime contract

Compiler CLI: `compile.exe SCHEMA_FILE MAX_OUTPUT_BYTES`. Success is a JSON envelope
with `status: compiled` and `artifact`; failures have an error code/path/message.
The artifact preserves the source schema, version, cost-model ID, limit and plan.
Save the envelope's `artifact` member as the input to `schema-runtime`.

Plan operations:

| Operation | Contents | Runtime behavior |
|---|---|---|
| array | Child plan and item-count bounds | Choose feasible count, reserve remaining items, execute children |
| number | Integer flag and minimum byte cost | Accept a numeric lexeme; check syntax, integrality and reserved bytes |
| string | Character length bounds and minimum byte cost | Ask for one string; check decoded length and reserved byte budget |
| finite | Complete finite value list, minimum serialized byte cost | Filter by remaining budget, select an index, emit its value |
| object | Ordered named slots, required flags and child plans | Reserve required suffix cost, decide optional presence, emit fields |
| dispatch | Controller name and feasible value/branch pairs | Choose controller, execute its compiled branch |

Compiler computes exact minimum completion costs. Runtime updates remaining resources
using these costs; there is no generic schema solver. Required suffix reservation
includes keys, delimiters and commas. Single available choices are deterministic and
do not consume an answer. Conditional branches retain optional fields unless a rule
actually forbids them; required-by-one-branch does not imply forbidden-by-the-other.

Runtime CLI: `schema-runtime ARTIFACT_FILE ANSWERS_FILE`. Answers are a JSON list of
integer choice indices, string values, or explicit failure events for the current state. Artifact version is `value-plan-v13`; older artifacts are rejected. It returns:

- `need_input`: next path, breakpoint kind, available options and answer position.
- `success`: completed JSON value and compact byte count.
- `error`: explicit failure; no partial value is returned as success.

The test harness replays an answer prefix to inspect the next breakpoint. This is a
CPU testing interface, **not** the eventual persistent serving interface or the
`serial-hole-v1` model-response framing. Presence options are omit/include. Invalid,
negative, boolean, out-of-range or surplus answers fail closed.

Runtime load checks artifact versions, minimum-cost metadata, supported literal
kinds and duplicate slots. These are consistency checks, not a proof that an
untrusted artifact implements its embedded source schema. Trust the compiler until
formal checking/refinement is implemented. Ordinary type/module checks are not formal
verification; this slice's claims are supported by exhaustive finite-domain testing.

## Validation and next work

Fifty-nine tests cover finite output languages under multiple budgets against an independent Draft 2020-12 oracle, string acceptance and nine scripted semantic scenarios. String tests are boundary probes, not exhaustive enumeration of an unbounded domain. They cover nested/optional
objects, conditional dispatch, infeasible branches, escaped/Unicode strings,
malformed inputs/answers and corrupted artifact costs. Tests also verify that pending
choices are never empty and that every explored success fits its byte limit.

The primary [24-task suite](../docs/benchmark_contract_tasks/README.md) now has five
unchanged tasks passing scripted CPU integration (T01, T02, T03, T06, T07); 19 remain unimplemented.
This is not measured model accuracy. The older 25-schema inventory is supplemental. Next: complete source validation and value-domain constructors, then a
persistent hole API and tokenizer-aware local masks before the SGLang GPU pilot. Scripted semantic traces are available now; no serving-integrated masks or LLM calls are claimed.
GPU session approval will be requested only after the CPU/model boundary is ready.

## Open-object response transport

The extra-fields hole returns a JSON object on the model wire. The CPU adapter passes
that object as serialized text inside the answer list, so large numbers never pass
through a floating-point JSON value. The runtime parses syntax iteratively, checks
decoded key uniqueness and declared-key collisions, and joins the extra fields to
the deterministic outline. Committed field context uses `serialized_json` wrappers.
Extra-field JSON masks and retries are not implemented yet; invalid whole responses fail
atomically. Numeric assertions remain pending: preserving a number is not enforcing
`multipleOf` or bounds.

Reproduce the unchanged benchmark integration and prompt trace:

```sh
.venv-structured-gen/bin/python -m implementation.run_benchmark_tasks --output docs/benchmark_contract_tasks/execution.json
```

Array records currently use COUNT followed by child holes; simple whole-list holes remain pending. The corpus-specific `self` metadata member is treated as an annotation. Other unknown keywords still fail closed until vocabulary handling is implemented.

## Finite-answer token masks (CPU)

`finite-mask REQUEST_JSON` tests the reusable C++ `FiniteMask` class. Requests supply
finite final-answer strings, decoded token bytes as vocabulary strings, the EOS ID,
a token budget (including EOS), and the token prefix already emitted. The result
lists allowed token IDs, or reports completion/no feasible completion. Invalid token
transitions fail. This interface is a test harness, not the production serving ABI.

Construction builds a prefix trie, precomputes token transitions and minimum token
distances to EOS. Runtime masks retain only transitions that can still finish within
the remaining token budget. Vocabulary strings must be actual decoded bytes, not
BPE display spellings. Empty tokens and non-EOS special tokens are disabled when
represented as empty strings. The CPU ByteLevel BPE adapter exports exact bytes, including partial UTF-8 tokens;
other decoder types fail explicitly. Serving integration remains pending.

This is appropriate for the already-enumerated option indices in CHOICE/PRESENCE;
it does not enumerate arbitrary JSON instances. It can also represent supplied
failure frames. The full mid-answer abort protocol is not yet wired into this core.
Length-constrained string, integer and JSON-list masks remain pending; unconstrained number masks are implemented below. Interval COUNT masks are implemented below. Tests
independently enumerate all token sequences over a small vocabulary and exercise
one original T06 compiler decision through masking, EOS, and generator handoff.
No logits, model quality, serving speed or GPU results are claimed.

## Count masks and real tokenizer checks

The same `finite-mask` test executable accepts `kind: "count"`, `min_count` and
`max_count`. Its automaton tracks digit length and comparison to bound prefixes;
it does not enumerate all allowed counts. Leading zeros, signs, decimal/exponent
syntax and whitespace are excluded by the **COUNT response codec**, not by a change
to JSON Schema number semantics. Every allowed count has its canonical decimal
representation. The final EOS counts toward the token budget.

AOT construction computes token transitions and minimum token distance to EOS.
Runtime uses these tables and remaining tokens. The interval 0–100,000,000 requires
fewer than 100 states. Tests compare the complete token language for small intervals,
cover exact-fit EOS limits, and return a masked count to unchanged benchmark T03.

`tokenizer_bytes.py` handles Hugging Face ByteLevel BPE only. BPE display characters
are inverted into bytes; added non-special tokens use their literal UTF-8 bytes;
special tokens are disabled except explicit EOS. Vocabulary entries can be byte
arrays in the C++ test protocol, preserving partial UTF-8 bytes without replacement.

The [recorded CPU tokenizer check](../docs/benchmark_contract_tasks/tokenizer_cpu.json)
uses **Qwen/Qwen3-4B**, revision `1cfa9a7208912126459214e8b04321603b3df60c`.
Only tokenizer files were downloaded, into ignored build storage. It checks all
non-special single-token decodes and selected concatenated round trips against the
installed Hugging Face tokenizer, then checks native mask outputs. This is neither
model inference nor a serving performance measurement.

```sh
.venv-structured-gen/bin/python -m implementation.tokenizer_bytes implementation/build/tokenizers/qwen3-4b --output implementation/build/tokenizers/qwen3-4b/bytes.json
.venv-structured-gen/bin/python -m implementation.check_tokenizer_masks implementation/build/tokenizers/qwen3-4b --output docs/benchmark_contract_tasks/tokenizer_cpu.json
```

To recreate that directory, fetch `tokenizer.json` and `tokenizer_config.json` from
`https://huggingface.co/Qwen/Qwen3-4B/resolve/1cfa9a7208912126459214e8b04321603b3df60c/`
and write the revision to `revision.txt`. The report includes both file hashes.

## JSON-number masks (CPU)

`kind: "number"` accepts JSON numeric syntax, including fractions and exponents,
with `max_value_bytes` and the usual token budget including EOS. It does not accept
surrounding whitespace in this wire codec. It is for unconstrained `number` holes;
`integer: true` fails explicitly, and numeric bound/multipleOf masks remain pending.
The runtime's existing exact whole-value integer check is not an integer token mask.

A nine-state lexical DFA is composed with decoded token bytes. AOT dynamic
programming computes minimum tokens to EOS for every DFA state and available byte
count. Storage is O(9B); construction is O(9 × total vocabulary bytes + B × E),
where E counts distinct (destination, token-byte-length) transitions. Token IDs
sharing that pair share the cost calculation. Runtime consults the table and
remaining budgets; it does not search for a completion.

Optional `compiled_max_bytes` builds a reusable table for a ceiling at least as
large as the current hole's `max_value_bytes`. The CLI rebuilds this table per test
request; caching/persistent serving integration is still pending. Constructing a
large table has a real memory cost and is not claimed to be constant time.

Independent tests enumerate short token sequences, comparing exact valid languages
under both limits; test exponent dead ends; and hand a masked `312.5` back to the
unchanged telemetry task. Real-tokenizer checks include an exact-budget `-1.2e3`
trajectory. No full-document or live-model decoding guarantee is claimed yet.

## Incremental JSON-string validation

`StringPrefix` is now shared by final runtime string acceptance and the CPU
`string-prefix` test harness. It accepts chunks of decoded token bytes, including
boundaries inside UTF-8, escapes and surrogate pairs. Rejected chunks leave state
unchanged. It rejects malformed UTF-8, unpaired surrogates, control characters and
invalid escapes; counts Unicode scalars; and accounts for compact output bytes.

Wire bytes and output bytes are distinct: an escaped Unicode spelling can be much
longer than the emitted UTF-8 value. Accounting reserves both quotes and includes
completed scalars; unfinished escapes/scalars are not committed. A closing quote
requires the minimum character count. Exceeding the maximum or consuming bytes
needed by the remaining minimum characters fails.

**The prefix parser alone is not a token mask.** Prefix acceptance does not certify that a
completion fits the remaining model tokens, or make every unfinished escape viable
under the byte bound. Use the separate canonical string mask below for token-budget reachability;
length-constrained masks remain pending. No fallback string or retry is used.
Tests cover every byte split of representative raw/escaped Unicode strings,
malformed input, exact limits and atomic rejection. The pinned real-tokenizer check
also feeds actual token byte chunks through this parser.

## Canonical Unicode string masks (CPU)

`kind: "string"` supports `min_chars` and `max_chars`, together with
`max_value_bytes` and the token budget including EOS. Unconstrained lengths use
`ByteDfaMask`; bounded lengths use a product of the canonical Unicode codec and
a decoded-code-point counter. Token/byte completion tables are prepared once per
domain. Character counts saturate at the minimum when there is no upper bound.

The 16-state DFA accepts the runtime serializer's canonical spelling: raw UTF-8 for
Unicode, short escapes where available, and lowercase `\u00xx` for remaining control
characters. Every valid Unicode string has such a spelling. Alternative spellings
such as `"\u00e9"` and escaped slash are excluded only at this wire interface; their
decoded values remain expressible as `"é"` and `"/"`. This also makes wire byte cost
identical to emitted JSON byte cost, avoiding inconsistent budget accounting.

AOT token transitions and minimum-token tables reserve the closing quote and EOS.
With 16 states, table storage is O(16B); construction and runtime costs follow the
number-mask description. No string values are enumerated. UTF-8 continuation states
allow tokens to split scalars. Pending CLI results include exact `wire_bytes` and
set textual `wire` to null if the prefix ends inside UTF-8; complete responses have
valid textual wire output.

Tests independently enumerate short token sequences, exercise all byte splits of
Unicode/control examples, check closure-budget dead ends, and return a masked date
to the original T01 generator. Real Qwen token trajectories include multilingual
strings and escaped quotes/newlines. Serving integration and the complete failure
control protocol are still pending; these are local CPU mask results.

## Persistent mask sessions and original T03 integration

`mask-server VOCABULARY_JSON` loads one immutable vocabulary and accepts JSON-line
commands over stdin/stdout. `compile` creates an immutable named domain; `start`
creates a session with its own byte/token budget; `inspect` returns allowed IDs;
`accept` advances one token; `cancel` discards a session; `drop` removes a domain
from the registry. Existing sessions retain shared ownership after a domain drop.

Every session has a generation ID and token position. Acceptance checks both;
cancellation checks the generation. Reusing a cancelled session name cannot accept
an old response or cancellation. Invalid tokens leave accepted state unchanged.
EOS completes the session; additional tokens fail. Registry/session lifetime and
interleaving are tested. The process is serialized; a production batch adapter and
structured error-code mapping remain pending. Error messages are diagnostic here.

`mask_client.py` is the CPU IPC transport. It keeps one process alive and reuses
native tables, but JSON transport and allowed-ID lists are not the final optimized
GPU ABI. The immutable native domain/session classes are separated from that IPC
layer so the serving binding can reuse them.

The [masked T03 trace](../docs/benchmark_contract_tasks/masked_cpu.json) runs the
unchanged score-extraction schema and task through all **12 holes**, using pinned
Qwen tokenizer IDs and scripted responses. Four domain profiles are compiled before
the first token. Each hole gets a fresh session, applies its actual remaining byte
limit, and reserves EOS within 64 model tokens. The final document passes the
independent validator and fixture checks. The original generator still replays its
answer prefix; persistent mask state does not imply persistent generator execution.
This harness is specific to T03's currently implemented domains and is not broader
benchmark coverage, learned semantic accuracy, or serving throughput evidence.

```sh
.venv-structured-gen/bin/python -m implementation.run_masked_benchmark implementation/build/tokenizers/qwen3-4b --output docs/benchmark_contract_tasks/masked_cpu.json
```

## Initial serving adapter

`native_logits.py` bridges observed request output IDs to persistent native mask
sessions. CPU tensor tests cover batch reordering, duplicate callbacks, changed
prefixes/configurations, cleanup, and retained probability mass. It preserves all
allowed logits and masks only disallowed IDs. Request-local state is not keyed by
batch row. Native sessions are released explicitly or by request finalization.

`sglang_processor.py` supplies the inspected SGLang hook; SGLang itself is not
installed or GPU-tested locally. `live_pilot.py` prepares and runs the unchanged T03
request without using scripted answers. Reference evaluation happens after output.
See [the bounded GPU pilot procedure](../docs/gpu_pilot.md) and its explicit remaining
limitations. The separate serial Transformers experiments below provide live-model results; serving throughput is still unmeasured.

## Implementation checkpoint: development workbench and comparisons

The loopback workbench runs with `python -m implementation.workbench --port 8772`.
It exposes the actual compiler and generator, original benchmark prompts, generated
questions, committed fields and terminal errors. It supports manual answers and an optional SSH-tunneled learned backend through
`--model-url http://127.0.0.1:8780`; it never reveals reference answers in prompts.

`python -m implementation.compare_contract_masks --tokenizer TOKENIZER_DIR --output REPORT`
runs the frozen 24-task suite against installed XGrammar and strict llguidance.
Normal fixed-key-order XGrammar and arbitrary-key-order XGrammar are separate
conditions. Only key serialization order is changed for the fixed-order condition.
Our probes use scripted value steering through the real runtime; baseline probes
replay token masks including EOS. Neither is model accuracy or a performance claim.

Type-array unions now preserve nullable alternatives, with required suffix/budget
reservation. Schema-location preflight catches malformed `items` and missing external
reference bundles before lowering; it is not yet a complete metaschema validator.

Integer holes now have native completion-aware masks. The wire codec is a signed
integer mantissa with an optional nonnegative decimal exponent; arbitrary-precision
integer values remain expressible. Fractional spellings such as `1.0` and negative
exponents are excluded at this wire interface, while the runtime still validates
mathematical integrality of arbitrary JSON number spellings. Seven DFA states use
the same AOT byte/token completion tables as number/string masks. Numeric assertions
and length-constrained string masks remain pending.

`implementation.live_comparison` is a single-GPU, serial correctness driver. It has
separate native local-mask, unrestricted-hole, XGrammar and llguidance conditions.
Extra-object holes temporarily use XGrammar for **object syntax only**, followed by
our collision/uniqueness checks. Dynamic local-mask table preparation is separately
recorded; not all such work is AOT yet. Explicit failure frames are unioned with the value language; leading transport
whitespace is handled before selecting either language. This permits abstention but does not guarantee factual judgment. No runtime speedup
is claimed from this diagnostic adapter.


The current compiler also supports acyclic document-local JSON Pointer references
(without assertion siblings or nested resource IDs), isolated anyOf, disjoint-type
oneOf, exact finite applicator domains, and unique arrays over finite string/
Boolean/null domains. Other reference forms, general conjunction merging, general regex syntax,
non-enumerated matching-item constraints and broader uniqueness remain pending.
Exact numeric assertions are implemented under the explicit numeric profile
described above. Unique arrays reserve the cheapest *distinct* suffix and preserve all
feasible value orderings; they do not enumerate full permutations.

See [the measured checkpoint](../docs/implementation_checkpoint_20261125.md) for
original benchmark outcomes and unresolved semantic failures. Unit-level feature
support is not whole-benchmark coverage.

Finite unique arrays also support one `contains` predicate reducible to exact finite matching/nonmatching domains, with `minContains`/`maxContains`. The compiler computes cost-aware count feasibility; the runtime offers feasible matching counts and retains every feasible item order. Nonfinite matching domains remain pending.

Finite-domain `contains` now also works without `uniqueItems`: repetition remains legal, matching/nonmatching capacities and minimum byte costs are computed exactly, and every feasible length and order remains reachable. The runtime uses partition minima and budget arithmetic, without SAT or enumerating complete arrays. Nonfinite matching domains remain pending.

The native regex constructor compiles fully anchored ASCII-positive patterns into a byte DFA over canonical JSON string spellings. It supports literal characters, positive character classes/ranges, `\\d`, `\\w`, ASCII control escapes, groups, alternation inside groups, and finite/unbounded repetition, intersected with string lengths. It uses ECMAScript end-anchor semantics (not Python's special final-newline behavior). The Unicode whitespace escape `\s` is also supported, as described in
[the whitespace constructor notes](../docs/regex_whitespace_support.md).
Unanchored patterns, general Unicode/complement classes, wildcards and several escape forms remain explicit constructor gaps; none are weakened to ASCII. DFA/token completion tables reserve EOS and respect the hole byte budget. There is no 256-state cutoff. Pattern determinization and token-table construction are AOT operations, although the prototype still initializes a domain lazily on its first hole.

Closed-object `dependentRequired` uses AOT transitive presence closure, including cycles and forbidden targets. Runtime presence choices propagate the closure and reserve all required suffix costs. It does not enumerate satisfying field subsets. Open-object dependencies and dependency/conditional composition remain pending.

## Exact decimal arithmetic groundwork

The compiler library includes `Decimal`, backed by Zarith, for exact decimal comparison, integrality and `multipleOf` checks. It retains arbitrary-precision exponents without expanding powers of ten. `dune runtest` covers large exponents and 14,140 small rational oracle cases. It now backs exact numeric assertion constructors and native masks, including
`multipleOf`, under the explicit numeric profile. Assertion lexemes remain exact
through compilation and model handoff; converting rounded floating-point values
back to decimal strings is not an acceptable substitute.
