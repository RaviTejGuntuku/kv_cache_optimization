# Bounded-array context admission repair (2026-12-09)

This local repair preserves the schema, source, prompt renderer, conversation history,
and available semantic choices. It does not establish formal verification or new GPU
performance/semantic results. The two experiment pods remain stopped.

## Why the previous bound was too large

The compact execution plan represented repeated array items with `/*`. Even when an
array had a finite small maximum length, its fields therefore received the generic
dynamic-path question envelope. Closed arrays of records also failed the static
question eligibility check. Multiplying that generic envelope by every possible item
produced inflated context reservations.

The plan now retains every concrete index path for bounded arrays when the finite
path set fits the existing 64-path analysis optimization. It renders every retained
path and reserves the maximum question cost. Larger sets fall back to the generic
bound; the supported execution domain is never truncated. Repeated items remain a
compact repeated plan, not an expanded execution tree.

Each concrete hole has a token allowance, including EOS. Feasibility checks use the
smallest allowance over the shared node's possible paths; context reservation uses
the largest. Undeclared paths use the configured default. The experimental profile
now assigns array scalar fields the same explicit 128-token scalar / 32-token numeric
limits as object fields, with a 512-token default. This is an explicit generation
configuration change, not a claim that greedy outputs remain identical under all
new limits. No schema constraints or prompt content are changed.

## Bugs caught during validation

- Expanding eligibility exposed a local constraints helper that passed an empty
  procedure table. Referenced item schemas could raise IndexError; it now resolves
  against the actual compiled procedures.
- The first array COUNT envelope incorrectly supplied collection constraints,
  overriding the runtime's synthesized integer count constraints. A regression
  comparing actual emitted questions against their bounds caught the underestimate.
  The envelope now constructs the same count decision as the runtime.

The earlier GPU Python/native budget mismatch was a separate stale-binary deployment
bug: see [PER_HOLE_NATIVE_DEPLOYMENT_BUG.md](PER_HOLE_NATIVE_DEPLOYMENT_BUG.md).

## Evidence and remaining scope

Results and validation records are in
`experiments/results/schemamason-local-admission-resume-20261209/`.
`cpu-final` and `stress-final` are the corrected implementation's runs. Earlier `cpu`,
`cpu-v2`, and `stress` directories are intermediate or interrupted diagnostics and
must not be used as final results. The 70-test regression suite passes, including
all-index prompt bounds, referenced array items, distinct per-index runtime token
caps, proof/reservation cap asymmetry, and generic fallback for large path sets.

Open objects and nested conditional menus still use conservative generic envelopes.
This repair does not make all previously rejected requests admissible. A refusal is
not proof that no schema-valid answer can fit. CPU adversarial completion checks
exercise termination and schema conformance, not model semantic accuracy or GPU
latency. Consult RESULTS.md in the result directory for the completed audit counts.
