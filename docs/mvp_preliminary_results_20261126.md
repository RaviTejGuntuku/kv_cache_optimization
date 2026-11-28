# MVP preliminary results — 2026-11-26

These are CPU compiler/runtime measurements. A fresh model comparison is pending;
compilation and scripted reachability are not model-generation success rates.

| Measurement | Result | Evidence |
|---|---|---|
| Original headroom44, unchanged schemas | 13 compiled, 2 rejected, 29 archived by dialect | [Summary](../experiments/results/20261126_mvp_v34/summary.json) |
| Historical constrained-decoder failure subset | 7 compiled, 2 rejected, 20 archived | Same summary; historical labels are not fresh baseline results |
| Deterministic candidate pilot | 24/25 compiled | [Pilot](../experiments/results/20261126_mvp_v34/corpus25/summary.json); not representative coverage |
| Full regression through required-tag fix | 510 tests passed, 386.5 seconds | [Log](../experiments/results/20261126_mvp_v34/verification/tag_full_regression.log) |
| Runtime sanitizer checks | 11 tests passed | [Log](../experiments/results/20261126_mvp_v34/verification/runtime_sanitizers.log) |
| Whole candidate/certificate audit | Running: 2,179 candidates + 29 certificate cases | Final counts pending |

## What changed

The three reproduced readiness gaps are fixed: redundant branch property
assertions no longer hide exact-one presence; independent conditional groups
execute as separate object components with completion reservations; modern `id`
metadata no longer blocks dictionary construction. The original stress12 court
schema now compiles without rewriting. The independent-groups test includes32
Boolean controllers without enumerating their joint assignments.

The broad audit also exposed a required-tag proof gap: a parent enum intersected
with a branch enum retained candidates that were actually impossible. The proof
now filters them with the exact finite checker. That compiler passed the510-test
regression. The broad audit keeps its earlier binary frozen so its measurements
remain comparable; subsequent fixes require separate rechecks.

A further local `anyOf` gap is fixed: each alternative may require a group of
fields, rather than a single field. Overlapping satisfying objects remain
reachable. All25 focused regression tests pass; the three observed required-tag
cases and the grouped-presence case now compile unchanged in a separate
[recheck](../experiments/results/20261126_mvp_v34/constructor_rechecks.json).
This final change is covered by focused tests; the510-test run above predates it.

Two more unchanged corpus schemas now compile: Angular workspace `o58453`
(single conditional field exclusion) and Snowplow `sp_367_Normalized` (string
choices containing only format annotations). The latter uses the default
annotation profile; it does **not** assert hostname/IP syntax. The21 focused
regression tests pass, including exhaustive finite-language comparison for the
conditional and a controller-rewrite rejection probe.
[Recheck evidence](../experiments/results/20261126_mvp_v34/local_rule_rechecks.json).

The two retained headroom rejections are stress31's overlapping open-object
`oneOf` and stress40's optional discriminator. They remain outside the selected
exclusive-partition constructor. The25-schema pilot's remaining rejection reaches
legacy `dependencies`; backward compatibility remains deferred.

## Concrete enforcement separation

On original stress35 (PII exact-one fields), scripted CPU probes show:

| System | Two valid probes | Two invalid probes: both/neither fields |
|---|---|---|
| Our native generator | Both reachable | Both blocked |
| XGrammar0.2.8, fixed and arbitrary key order | See raw probes | Both admitted by masks |
| llguidance1.9.1, strict, no `oneOf` coercion | Matcher construction rejected | Not run |

[Raw replay and settings](../experiments/results/20261126_mvp_v34/headroom35_masks.json).
This demonstrates an enforcement distinction on this schema, not an observed
LLM failure rate, universal baseline behavior, or a speed advantage.

## Next measurement

The prepared21-task GPU comparison includes19 positive tasks and2 expected
compiler-rejection cases, reported separately. It compares our engine, plain
decoding, XGrammar in both key-order modes, llguidance and JSONformer with the
same model. All21 CPU preflight expectations passed. The existing pod is stopped;
a new billed session requires approval. No new GPU results are claimed here.

Remaining work includes completing the whole-corpus audit, triaging and rechecking
in-scope failures, and measuring model completion. Explicit format-assertion
constructors remain unfinished; default format annotation handling is available.

## Completed whole-suite compilation checkpoint

The full audit is ongoing, but two suite partitions have finished. These counts
cover the selected active candidates/certificate cases, not every original source
schema (archived dialects and previously screened exclusions are outside them).

| Suite partition | Selected | Frozen-v34 compiled | Rejected | Observation timeout |
|---|---:|---:|---:|---:|
| ExtractBench | 5 | 5 | 0 | 0 |
| JSONSchemaBench test | 1,342 | 1,315 | 18 | 9 |

The six separately recorded constructor fixes increase the JSONSchemaBench
compiled count to **1,321/1,342**, combining the frozen audit with unchanged-source
rechecks. The remaining12 rejections concern legacy `dependencies` or
`additionalItems`; no legacy adapter was added. The9 timeouts are incomplete
measurements at a60-second observation limit, not proofs of unsupported or
unsatisfiable schemas. The other suite partitions are still running.

[Checkpoint summary](../experiments/results/20261126_mvp_v34/completed_suites_checkpoint.json)
and [per-schema records](../experiments/results/20261126_mvp_v34/completed_suites_checkpoint.jsonl).

## Superseding audit policy

By user decision, subsequent compilation comparisons have **no automatic time
limit**. Slow cases are monitored and investigated individually; an interrupted
attempt remains unresolved and can be retried. This does not change generator
output limits. Historical60-second observations remain preserved as historical
measurements, not permanent schema exclusions.

The [active-corpus comparison](../experiments/results/20261126_active_compilation_comparison/README.md)
uses all2,391 active rows, rather than only2,208 feature candidates/certificate
cases. It separates XGrammar schema-to-grammar acceptance from token-mask
preparation and records llguidance's strict construction behavior. Acceptance
counts do not establish that all original constraints are enforced.
