# Completed CPU compiler audit — 2026-11-28

The frozen original sweep completed all **2,386 corpus rows**: **2,209 compiled**,
177 returned errors. These are compilation outcomes, not end-to-end generation
results. Original manifests, binaries, responses and operational-interruption
notes remain unchanged.

## Corrections and separately versioned evidence

- Exact DFA construction/serialization fixes: all four original process-failure
  cases compile in the separate final DFA follow-up (1.10–95.87 seconds).
  Three artifacts remain about1GB; no generation readiness claim is made for them.
- Bounded-recursion error propagation:18/23 selected failed rows now compile
  (17 distinct schema hashes); the other five expose different construction
  exclusions. See the recursion-profile follow-up and remaining-dispositions doc.
- Conditional menu metadata: controller constraints now match the executable
  branch. All11 acceptance regression methods pass, exercising all21 originally
  flagged exact-construction identities with separating witnesses.
- Fifteen other acceptance flags were independent-screen false positives.
  Unused definitions, inapplicable keywords and effective-dialect annotations
  must not be counted as enforced features.

These follow-ups replace selected observations; they are not extra schemas and
are not a fresh whole-corpus run of one final binary. Do not present a stitched
count as a uniform final-version benchmark. No original GPU result was changed.

## Remaining limitations, classified rather than silently fixed

The review documents distinguish conservative oneOf partition proof limitations,
regex dialect/adapter limitations, identical bundled-resource ID handling,
general uniqueness exclusions, and local intersection/normalization gaps.
Escape287 has an invalid type; Escape753 is independently unsatisfiable. Remaining
construction gaps are recorded, not claimed implemented or inherently intractable.

- [Acceptance review and regressions](schema_corpus_acceptance_review.md)
- [Remaining case-by-case dispositions](schema_corpus_remaining_dispositions.md)
- [Bounded-recursion regression diagnosis](schema_recursion_audit.md)
- [Compiler resource contract](compiler_support_contract.md)

Final readiness: **865/865 Python tests pass**, and the OCaml suite passes.
Full logs and start/end source/binary hashes are saved in
`experiments/results/20261128_optimized_readiness/`. The audit monitoring task can
close: all rows are recorded and discrepancies have documented dispositions or
tested corrections. Future feature expansion and a fresh final-version corpus
sweep are separate tasks.
