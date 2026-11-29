# Compiler support versus execution resources

Current decision, 2026-11-28. Structural/algorithmic policy determines schema
support. Plan size and the largest possible output are not support heuristics.
This supersedes the fixed whole-document admission behavior of historical runs.

## Strict path

1. Decode/normalize the original schema and apply structural policy checks (for
   example prohibited interacting applicator compositions). Unsupported rules
   retain a schema location and algorithmic reason.
2. Lower with `MAX_OUTPUT_BYTES=schema`. The artifact records
   `compilation_mode: schema_preserving` and `max_output_bytes: null` before
   execution preparation. No fixed 100 MB document limit participates.
3. Build local execution domains from schema bounds and the explicitly recorded
   finite generation profile for unbounded domains. Defaults are fallbacks: a
   required minimum of17 cannot be rejected by a fallback of16. Explicit finite
   schema bounds/enum alternatives are preserved. Capacity requirements can
   require a larger local domain than the fallback.
4. Derive execution bounds using checked arithmetic and shared plans. A large
   mathematical upper bound is not an allocation request or an unsupported
   feature. Dictionary bookkeeping uses schema-relative bounds and sparse costs,
   rather than arrays indexed by the global output budget.
5. Execute with independent local completion allowances; operational time/context
   exhaustion remains an execution result. Do not replace the contract with a
   shared answer-token pool or arbitrary hole-count cutoff.

## Failure accounting

- Unsupported feature/combination: a structural rule excludes the schema.
- Unsatisfiable schema: the constraints have no satisfying instance, with a
  supported reasoning procedure establishing that result.
- `RESOURCE_PROFILE_UNAVAILABLE`: executable specialization lacks a necessary
  finite profile or native representation; this is not feature unsupportedness.
- `RESOURCE_CAPACITY_UNAVAILABLE`: actual native representation cannot carry
  execution metadata; this is an operational preparation result.
- Crash/memory exhaustion: compiler or infrastructure failure, not unsupportedness.

The compiler still receives numeric, recursion and local execution profiles where
needed for executable lowering. They are recorded, not silently treated as feature
policy. Schema mode propagates resource failures rather than omitting an optional
field, branch or additional-property domain. Python execution-preparation failure
no longer overwrites a successfully compiled result. Legacy numeric-budget CLI
behavior is retained solely for reproducibility.

## Regression examples

- `minItems:17` with a fallback of16: derive allowance17 and retain the schema.
- An optional string with `minLength:100000001`: keep both presence alternatives;
  the absent branch still executes without allocating the large possible value.
- Explicit property-name enum containing an eight-byte wire key with fallback6:
  retain the finite key alternative.
- A large supported array maximum: do not reject because maximum document bytes
  exceed100 MB; allocate only what execution actually constructs.

All12 Experiment1 schemas passed local preparation after the refactor. The
2391-row independent corpus profile is a feature screen, not a satisfiability
oracle. Broad audit mismatches require independent review, not rewriting the
profile to agree with implementation. Preserve frozen binaries and old results;
recompile fixed cases in separately identified cohorts.
