# Prepared schema reuse: implementation and measurement contract

2026-11-28. Disk and in-memory support is implemented through
`implementation.prepared_schema.PreparedSchema`. This is a versioned JSON data
executable, not native ELF machine code. It stores actual prepared native tables
and optional XGrammar syntax-shadow artifacts, not recipes that rebuild them.
The new `implementation.resident_experiment` runner uses these entry points;
GPU measurements are pending and no measured GPU cache speedup is claimed.

## Usage

```python
from implementation.prepared_schema import PreparedSchema

with PreparedSchema.prepare(schema, vocabulary_path, tokenizer, vocab_size,
                            mask_mode=2, measure_mass=True) as executable:
    executable.save("schema.bundle.json")
    first = executable.generate(fresh_session_1, task_1, source_1)
    second = executable.generate(fresh_session_2, task_2, source_2)

with PreparedSchema.load("schema.bundle.json", vocabulary_path, tokenizer,
                         vocab_size, schema=schema) as executable:
    third = executable.generate(fresh_session_3, task_3, source_3)
```

Each session must be unused and use the handle's tokenizer object. The API rejects
concurrent handle use, used sessions, incompatible tokenizer/schema/policy/options,
corrupt data and version mismatches. Serialization is atomic and refuses overwrite.
`python -m implementation.prepared_schema --help` exposes CPU `prepare` and GPU
`run` commands. Run always requires an already-authorized GPU; it does not provision.

Trust boundary: load trusted compiler-produced bundles. Integrity hashes detect
corruption, not maliciously replaced data with recomputed hashes. The native loader
checks structural safety; this is not a formal verifier for arbitrary hostile tables.

## Current implementation

OCaml emits a JSON generation plan. C++ accepts `schema-runtime ARTIFACT
--interactive`. The strict Python path certifies that artifact, prepares native
mask domains and completion tables in PreparedMasks, probes reachability and seals
the registry before model generation. It also prepares syntax-shadow masks when
mass measurement requires them. Earlier statements about dynamically preparing
mask domains described generic HoleMasks, not this sealed strict path.

The latest experiment runner calls prepare_strict_source (use_cache=False), creates
a new HoleMasks service, and calls prepare_strict inside generate_sequential for
each evaluation. It then writes a temporary artifact and opens a fresh runtime.
Consequently, the existing experiment runner still repeats substantial strict preparation;
the new PreparedSchema entry point avoids this work on reuse.
Caching schema JSON alone or retaining the generic domain cache is insufficient.

## Reusable object and request object

PreparedSchema owns immutable plan, normalized/effective schema and prompt metadata,
completion certificate, tokenizer-linked native transitions/completion tables,
registry/spec inventory, optional syntax-shadow compiled grammars, and provenance.
It does not own input source, task instruction, answers, output prefix, uniqueness
sets, counters, selected branches, active matchers, sampling RNG or model KV.

New document: acquire compatible PreparedSchema, create fresh execution/matcher
state, bind task/source, initialize a fresh conversation, generate, independently
validate, and dispose request state. Mutable shadow matchers must be cloned/reset
or separately instantiated per request. Do not share current parser state between
requests or assume a serial reset permits concurrent use.

The sole user-managed persisted representation is `schema.bundle.json`. On prepare
or load, the handle materializes its refined plan once in an owned temporary
directory for the existing C++ file interface. All documents reuse that path;
close removes it. This is a private implementation detail, not another artifact
the user must save. Diagnostic plan/inspection exports are optional. A fresh C++
process still reads/parses that plan per document; eliminating that cost would
require a resident runtime or native in-memory loader and is not yet implemented.

Cache key includes canonical schema plus resolved reference closure, dialect and
format policy, prompt-relevant descriptions, compiler/runtime artifact ABI and
revision, numeric/generation profile, completion policy, tokenizer vocabulary
bytes and EOS mapping, mask mode and instrumentation/shadow requirements.
Changing any dependency must invalidate reuse. Cached rejection is separate from
a valid compiled artifact. Never treat a missing/incompatible bundle as a warm hit.

## Three execution conditions

| Condition | Included before generation |
|---|---|
| Cold preparation | Schema compile, certification, token linking/table construction, fresh runtime init |
| Disk-loaded artifact | Read, integrity/version checks, deserialize prepared data, fresh runtime init |
| In-memory artifact | Lookup/compatibility checks, acquire prepared assets, fresh runtime init |

All conditions load the model/tokenizer service consistently and initialize fresh
cross-document KV. Within-document KV remains enabled. First-ever model/tokenizer
startup is reported separately from schema cold preparation. Disk-loaded means a
new process or empty application artifact cache; OS page cache may still be warm.
Label that fact rather than claiming physical cold-disk latency. Do not flush
machine-wide caches during shared GPU runs.

An on-disk bundle must contain actual linked tables, not recipes that recompile
on load. Use explicit versioned data and integrity hashes, never executable pickle.
Write atomically; reject corrupt/mismatched artifacts with a distinct error. Log
load/recompile fallback separately; warm-only measurement must fail on cache miss.
File size, in-memory retained bytes and peak load memory are separate metrics.

## Baseline parity (inspected installed versions)

XGrammar0.2.8: GrammarCompiler(cache_enabled=True,max_threads=1), reusable
CompiledGrammar, GrammarMatcher per document; serialize_json/deserialize_json
support persistence. Compiled grammar includes token-mask preprocessing; retain
both any_order settings with separate identities. Charge serialization when
building persisted artifacts and deserialization/checks when loading them.

llguidance1.9.1: LLMatcher.deep_copy() and reset() support in-memory reuse of an
initialized matcher; reset is documented as rollback to the initial state. Use a
pristine template plus fresh clone, or verify serial reset for serial requests.
No equivalent public compiled-parser serialization API was found in this pinned
Python interface. Saving grammar_from_json_schema's string is an intermediate
representation reload that still constructs LLMatcher, not compiled-parser disk
reuse. Report it as such or mark native compiled disk load unavailable. Do not
claim llguidance lacks all caching based on this limitation.

Sources: https://github.com/mlc-ai/xgrammar/blob/main/python/xgrammar/compiler.py
and https://github.com/guidance-ai/llguidance/blob/main/python/llguidance/_lib.pyi .
Pinned installed APIs, not current-main-only features, determine experiment behavior.

## Acceptance checks before measuring GPU performance

- Same schema, two distinct documents: fresh and reused paths produce identical
  allowed-token sets for fixed prefixes and identical completion decisions.
- New request resets all counters/seen values/branches and receives fresh context.
- Reload roundtrip retains plan, tables, certificate and prompt semantics.
- Changed limits, schema descriptions, references, tokenizer or EOS refuse reuse.
- Corrupt/truncated or wrong-version bundle rejects; no silent rebuilding in warm mode.
- Warm strict run makes zero schema-compile and token-table-build calls. Instrument
  these boundaries, rather than inferring a cache hit from lower latency.
- Record separate cleanup/init time and distinguish reuse from cache-size eviction.
- Baseline reset/clone/deserialize paths pass equivalent fixed-prefix tests.

## Integration status and next steps

1. DONE: strict preparation separated from task binding; generate_sequential accepts
   sealed prepared masks while existing cold behavior remains available.
2. DONE: owned sealed registry reused with fresh native sessions and document runtime;
   serial-only locking protects mutable syntax shadows.
3. DONE for the 12-task resident pilot: separate preparation, fresh-state and
   generation timers, native cache statistics, fresh document KV and baseline reuse.
   The larger paired cold/resident paper runner remains separate work.
4. DONE: versioned export/import of all seven native mask kinds, transitions,
   completion tables and exclusion capacities; compiled syntax shadows persist too.
5. Wire pinned baseline reuse adapters and CPU equivalence probes; run a real small
   GPU pilot before broad cold/warm/disk comparisons.

## Reporting and hypothesis

Primary warm performance is end-to-end time to a schema-valid (and, for extraction,
semantically correct) document with resident artifacts, not just microsecond lookup.
Always show cold preparation, disk loading and amortized costs alongside it. A
compile-once design is not unique to our system; the potential advantage is less
learned structural work plus reliable execution after preparation.

ForN uses: preparation + sum(lookup/init + model/runtime generation + validation).
Show N=1,5,10,100 as amortization projections when not directly measured; do not
invent empirical throughput for projected counts. Reuse need not improve model
inference time. Baselines may improve enough that our relative lead shrinks.
