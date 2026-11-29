# JSON Schema enforcement gaps: source audit and CPU probes

Date: 2026-11-29. These are JSON Schema Draft 2020-12 constraints, not new JSON
syntax. This is an authored separating-example suite, **not** an upstream semantic
benchmark or a replacement for the frozen60 extraction workload.

## Evidence

- Installed/tested XGrammar0.2.8, release commit
  `97787376faee5ed8466cfad57c99855e4ce2f6aa`.
- Current upstream main source checked at
  `3fe39321a6f24c90c2cc4fa4519b87e22367bcfc`; not built or performance-tested.
- Both converters warn on conditionals, dependentRequired/dependentSchemas and not;
  arrays warn on uniqueItems/contains/minContains/maxContains; number multipleOf
  and pattern+length combinations are also unsupported. Current main references:
  cpp/json_schema_converter.cc:842,1094,1188–1200,1216.
- Run: `.venv-structured-gen/bin/python -m experiments.analysis.xgrammar_feature_gap_audit`
- Output: experiments/results/20261129_xgrammar_feature_gap_cpu/results.json.
- XGrammar byte-vocabulary matcher probes include EOS, strict_mode=False,
  max_threads=1, cache disabled, both any_order=False/True. Both accept every
  deliberately invalid instance in cases.json. Independent Draft202012Validator
  confirms valid fixtures valid and invalid fixtures invalid.
- Our compiler accepts seven of nine cases (six feature families). Scripted real
  runtime steering reaches every valid target but none of the invalid targets.
  This is reachability, not model quality: deterministic emitted values can differ
  from an invalid requested target. Missing dependent fields can prevent the test
  filler answering; this is not a learned-model result. Existing dependency,
  record-contains and regular-value-intersection tests independently exercise
  runtime enforcement and invalid-answer handling.
- Our compiler rejects the joint-property-exclusion and overlapping numeric oneOf
  examples. These are explicit negative controls; do not claim them as coverage wins.

## Supported differences to target

| Feature | Concrete case | Our scope | XGrammar0.2.8 probe |
|---|---|---|---|
| if/then/else | air implies insured=true | Supported local controllers/branch rules; not arbitrary compositions | Allows air + insured=false |
| dependentRequired | card implies billing | Positive field-presence implications, including supported chains | Allows card without billing |
| uniqueItems | two distinct enum values | Finite/scalar domains and supported closed records; not general array-containing records | Allows [a,a] |
| contains + minContains/maxContains | exactly one manager | Supported finite/scalar predicates and single-field record predicates | Allows zero or two managers |
| pattern + minLength/maxLength | uppercase code length3..5 | Supported regular-language intersection | Allows A |
| decimal multipleOf | number in quarter increments | Exact decimal constraints under execution numeric profile | Allows1.3 with multipleOf0.25 |

Full schemas, valid instances and invalid separating instances are in cases.json.
The numeric spelling bug found in the semantic60 audit remains a separate limitation;
this does not justify claiming every source spelling is accepted by our current masks.

Do not claim generic dependentSchemas, arbitrary not/oneOf, propertyNames,
patternProperties, static refs or ordinary enums as blanket XGrammar gaps. Our
compiler lacks dependentSchemas. XGrammar implements key constraints and many
common applicators. uniqueItems compares whole values, not business-key/id uniqueness.

## Workloads to exercise these differences

Current60 has18conditional tasks and6uniqueItems tasks, but ZERO dependentRequired,
contains/minContains/maxContains, propertyNames, patternProperties or
unevaluatedProperties tasks. Counts are keyword presence, not branch coverage.

Unchanged upstream semantic tasks already available:
- T06 / mdonigian eval255: cheese microlattice flag requires culture lineage.
- T12 / eval415: FT8 radio log requires sequence frame/hash.
- M-eval276: washed rind requires washing interval, else excludes it; milk trace.
- M-eval296: barbecue category determines required measurements.
- M-eval042: distinct apiary frame samples.
- M-eval052: distinct cave waypoints (our existing output omits other source facts).
- M-eval219: distinct dating methods (our existing output chooses one wrong method).
XGrammar generated valid instances on these current runs. These exercise keywords
but do not demonstrate an observed XGrammar enforcement failure by themselves.

Existing authored supporting tests, clearly separate from upstream results:
- S06: distinct color choices, uniqueItems.
- S07: distinct colors plus exactly one matching color.
- S08: exactly two ready statuses among three entries (not in original12).
- S10: request→review→audit dependentRequired chain.
Original12 included S06,S07,S10; current60 does not. This explains part of its
stronger emphasis on our feature-enforcement advantages.

Source scarcity: pinned mdonigian109 extraction tasks and Benchson150 create-test
cases contain no dependentRequired or contains-count tasks. Benchson has useful
key-schema tasks (bxci.schema-1.0.1, staticwebapp.config, partial-repo-review), but
these declare older dialects and need a separately labeled compatibility audit.
Key patterns alone are not a proven XGrammar gap.

Recommended evaluation: keep the semantic60 fixed; separately report a feature
conformance cohort with these existing S-cases and the authored separating probes.
Retain upstream semantic tasks to measure extraction quality. Do not select only
observed failures or imply that unconstrained/XGrammar must fail every natural
prompt merely because its grammar does not enforce a constraint.
