# Deterministic prompt screen — December 7, 2026

Vista job1201169 completed in21m13s, exit0. Run:
`experiments/results/20261207T211724Z__prompt_comparison_tacc_pilot`.
All161 inventory files synced and verified locally. Fixed12 diagnostic tasks,
four variants, Qwen3-8B BF16, greedy, reasoning off, mask2, no retries.
All48 documents completed and independently passed schema validation.
This is development-task evidence, not a held-out accuracy estimate or a proof
of universal completion. The runner records that typed context certification
is not established.

| Template | Automatic semantic pass | Automatic fail | Review | Source-inspected pass |
|---|---:|---:|---:|---:|
| Previous local-v1, saved same12 | 3 | 7 | 2 | 4 |
| Scalar wording | 6 | 3 | 3 | 8 |
| Optional-object child descriptions | 3 | 7 | 2 | 4 |
| Canonical record prompt order | 3 | 7 | 2 | 4 |
| Combined | 6 | 2 | 4 | 9 |

Source-inspected counts are analyst assessments, not rewritten automatic scores
or newly submitted user approvals. M364's “mild anise” is the same previously
approved paraphrase. Scalar/combined M076 copies the source's coating damage
description and correctly extracts HMS; its sole review issue is wording.
Combined M086's sole review issue, “strong yellow reaction,” is source-supported;
it also restores the missing habitat and correct batch ID. M219's repeated
literal `</think>` remains a semantic failure in every variant, even though
the automatic scorer calls it review. Raw scores remain unchanged.

## What improved

Scalar instruction changes from “Return a JSON string” to “Return only the JSON
string value, not the field name or a key-value object.” Calendar now returns
Annual Tech Innovation Conference and the correct date/time/location, M176
returns Brighton-Valley-2026, and M267 returns HULL-8721A instead of field names.
For the calendar's first token, removed probability mass drops from0.99999946
to0.000000836; for M176, from0.99984914 to0.000001136. The unmasked argmax changes
from an object opener to the legal string opener. Masks themselves were unchanged.
This supports the diagnosed answer-format mismatch for these cases.

Presence descriptions restore M086 habitat even in the presence-only variant,
but its batch-ID error remains until scalar wording is also fixed. Combined
therefore removes all factual errors for M086; only a benign paraphrase remains.

## What remains

- M296 still chooses chicken instead of source-supported brisket.
- T09 still omits retention_type and slopes. Sorting the prompt did not fix it.
- M219 still fills its notes string with repeated `</think>` after a short prefix.

Combined is the strongest candidate on this screen, but contains an order change
with no demonstrated benefit. A scalar-plus-presence-only variant has not been
measured and must not be assigned the combined score. The older typed template
had5 automatic passes on these same12; its other3 review cases also require source
inspection before making a reviewed comparison. No claim of improvement across
the entire60 or other models is established by this screen.
