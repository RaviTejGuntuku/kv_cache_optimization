# AllSAT, joint selection, and benchmark coverage

2026-11-23. **Historical alternatives, not the selected design.** The user rejected
bounded compilation/AllSAT enumeration as the support policy. The selected policy
rejects interacting applicator composition while allowing separate choices, even
when nested; see [current design decision](json_generation_design.md#2-selected-feature-scope-decisions).
The numerical cutoffs below are retained only as a record of the superseded proposal.

## What is enumerated

Enumerate semantic structural configurations (field presence, finite alternatives,
and relevant finite discriminator values), not all strings/numbers/JSON documents.
Keep constrained value holes. Define the projection explicitly; do not expose
auxiliary SAT encoding variables or duplicate routes to the same configuration.
Array length and dynamic object keys require declared bounds or separate decisions.
Exact feasibility of the remaining holes is a separate compiler obligation.

## Complexity

For a Boolean formula of size L with n variables and K satisfying assignments:

- AllSAT is an enumeration problem; Enum-SAT is EnumP-complete under the
  solution-preserving reduction framework described by
  [Strozecki, Chapter 2](https://yann-strozecki.github.io/these_strozecki.pdf).
  SAT decision is NP-complete; counting solutions (#SAT) is a different problem.
- Explicit n-bit output requires Omega(K*n) work; K can equal 2^n.
- A direct exhaustive algorithm takes O(2^n*(L+n)) time. This is an upper bound,
  not an exact prediction for a modern solver.
- General AllSAT has no output-polynomial algorithm unless P=NP; polynomial
  delay including preprocessing/termination is also excluded under that assumption.
- Compact implicants and projected enumeration can reduce representation size,
  but a compact partial assignment represents many full assignments. See
  [Spallitta et al.](https://arxiv.org/abs/2410.18707).

## Choice probabilities

Sequential conditional sampling can represent any joint distribution by the
probability chain rule. It is not inherently statistically invalid. However,
prompting an LLM with separate local choices need not reproduce the distribution
from a prompt listing complete configurations. Schema independence is not semantic
or probabilistic independence. Greedy local choices also need not give the most
probable complete assignment.

Listing all configurations does not remove option-order bias. Measure accuracy
and decision consistency under option permutations, as motivated by
[Pezeshkpour and Hruschka](https://aclanthology.org/2024.findings-naacl.130/).

## Candidate pilot limits

For a joint structural selection, pilot 64 complete configurations, at most
4,096 tokens of serialized options, and 1 second of compilation per schema on a
specified CPU. These are starting budgets, not correctness theorems or measured
performance claims. Sweep candidate limits 8/16/32/64/128/256, record option token
length, and measure solver time separately.

Enumerate until exhausted or until a 65th distinct configuration is found. A
64-choice list is complete only if enumeration has finished. Timeout, unknown,
or overflow means unsupported under this policy, never unsatisfiable. Do not
silently truncate to 64 and claim full solution-space coverage.

## Concrete benchmark consequence

ExtractBench's 10kq `$defs.metric_entry` requires both:

- `scale`: null or integer (2 type alternatives).
- `value`: null, number, or string (3 type alternatives).

Holding the other choices fixed, there are 6 feasible type configurations per
entry. All six were checked with the original definition using representative
values. The schema uses this definition in arrays including income-statement
revenue and balance-sheet cash. For a fixed number r of entries, independent
scale/value configurations alone give 6^r possibilities:

| Entries | Configurations, excluding other choices | Fits global cap 64? |
|---|---:|---|
| 1 | 6 | Yes |
| 2 | 36 | Yes |
| 3 | 216 | No |
| 4 | 1,296 | No |

This is a lower bound on structural configurations, not the number of complete
JSON instances or a count of actual gold-output rows. It demonstrates that a
global cap can exclude simple extraction tasks with no hard SAT interaction.

## Alternative syntactic policies: measured screening survivors

Start with pools in the composition audit. First exclude cases flagged for cycles
or unresolved references. The columns below then apply syntactic screens only.
They are NOT proven support rates or AllSAT counts.

| Pool | Original total | No flagged cycle/ref issue | Ban all three operators | Ban nesting after wrappers | Ban observed same-instance/sibling composition |
|---|---:|---:|---:|---:|---:|
| Benchson | 150 | 139 | 107 | 137 | 139 |
| mdonigian | 500 | 500 | 454 | 500 | 498 |
| ExtractBench | 5 | 5 | 0 | 5 | 5 |
| JSONSchemaBench test | 2,855 | 2,735 | 2,239 | 2,644 | 2,690 |
| SchemaBench Complex subset | 888 | 808 | 529 | 742 | 778 |
| SchemaBench Escape local | 825 | 754 | 574 | 704 | 738 |

Computed from [per-case audit](composition_patterns.csv). Detection limits and
subset selection are documented in [composition screening](composition_patterns.md).
No nesting rule guarantees tractability; other keywords can couple choices.

## Architecture alternatives

| Policy | Completeness / coverage consequence |
|---|---|
| Global complete configuration list | Matches joint-selection preference; simple schemas can exceed the cap |
| Joint lists per schema-independent component | Avoids global products; changes the model selection protocol and needs semantic-quality tests |
| Compact full plan shown to model; model emits a joint assignment | Preserves structural possibilities without listing them; validity still needs exact enforcement |
| 2-CNF/Horn or bounded-interaction-width fragments | Useful tractable structure where recognized; exponential output can still defeat a full-list interface |
| Larger bounded AllSAT compilation | More interacting cases may compile; output presentation remains a separate bottleneck |
| Truncated/top-k candidate list | May improve practical reach, but explicitly sacrifices full solution-space coverage |

Exact cutoff acceptance cannot be inferred from nesting counts. It requires a
defined projection, exact compiler, generation limits, and completed enumeration.
