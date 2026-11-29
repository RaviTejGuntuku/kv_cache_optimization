# Property counts for open and patterned objects

Artifact version 33 adds optional typed count metadata to dictionary plans. Older runtimes reject this version rather than ignoring the bounds. The updated runtime still reads versions 31 and 32.

## Accepted construction

Named fields, required names, disjoint pattern domains, additional-key rules and supported `propertyNames` predicates can combine with `minProperties`/`maxProperties`. Every key counts, including additional keys. Count/dependency or count/conditional interactions remain separate unsupported combinations; this change does not relax those boundaries.

Required names are emitted first, but all optional-key orders remain available. The model selects optional key domains and keys, then their values. Stopping is offered only after the minimum is satisfied; reaching the maximum stops deterministically.

## Ahead-of-time work

For each disjoint canonical key language, dynamic programming counts accepted keys by wire length within the declared byte budget. Counts saturate at twice the maximum possible property count. Each key length receives the cost `key bytes + colon + minimum value bytes`. Required keys are excluded from remaining capacity. A merged cost histogram establishes the cheapest distinct entries needed to satisfy the minimum. Braces, commas, required values and optional entries all contribute to the certificate.

The maximum possible property count is also bounded by the output budget: even the empty key and a one-byte value cost five bytes per entry including separators, with one extra byte for braces. This is a derived bound, not a feature cutoff. Insufficient bounded key capacity or bytes reports `NO_INSTANCE_WITHIN_LIMITS`; contradictory explicit bounds or too many required names report `UNSATISFIABLE_SCHEMA`.

## Runtime invariant

The remaining byte budget always admits the remaining required entries. While emitting required values, reserve all later required entries and the cheapest necessary optional entries. For an optional key, reserve the cheapest `m-1` remaining entries before choosing it, where `m` is the outstanding minimum. After selecting the key, remove it from capacity and recompute the exact suffix reserve before offering the value hole.

This does not eliminate feasible alternatives. If the selected entry is outside the cheapest `m-1`, that reserve remains available. If it is among them, the selected entry plus the cheapest remaining `m-1` costs exactly the previously feasible cheapest `m` total. Value generation then receives the residual budget after the actual suffix reserve. Every valid target within the limits can retain its own key order and values.

The runtime updates counters, a used-key exclusion set and a cost histogram. It does not enumerate key sets, invoke SAT/SMT or retry a rejected document. Runtime histogram queries are linear in the represented cost range; fresh-key queries use the existing DFA/exclusion machinery. Artifact validation independently checks supplied capacity histograms, consistent with other existing distinct-value artifacts; serving can amortize artifact loading separately.

## Evidence

Sanitizer-backed oracle probes cover every subset/permutation of a small finite key domain at six budgets, required values with optional patterned/additional fields, and unbounded key languages. Additional tests check key-hole byte allowances, finite exhaustion, exact minimum cost, forced maximum stopping, forbidden values and corrupted count metadata. A finite example with keys `a`, `bbbb`, `cccccc`, zero values and exactly two properties preserves both orders of `{a:0, bbbb:0}` at 16 bytes and rejects choosing `cccccc`, which cannot leave a valid completion.

These are native generation/enforcement probes. They do not measure learned-model quality, success rate or serving throughput.


Checkpoint validation: 30 focused tests, 17 sanitizer tests and the complete 467-test regression passed. The unchanged headroom44 audit remains 32/44 (17/29 historical constrained-decoder failure schemas). Count support expands the declared contract but does not change first-blocker coverage in this corpus. Raw summaries and regression logs are in `experiments/results/pilot_20261126_headroom44_counted_dictionaries/`.
