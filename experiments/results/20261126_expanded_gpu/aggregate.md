# Completed expanded comparison

Completed selected development set; first-pass request times, not warm latency. One greedy sample per task/method provides no statistical confidence interval. Mutually valid outputs need not have equivalent semantic quality, content, length, or token work. No failed/rejected/invalid output timing enters speed comparisons.

All 432 measurements are present. Validity below means schema conformance; each cell is valid / total tasks.

## benchmark

| Stratum | ours_local_masks | plain | xgrammar | xgrammar_any_order | llguidance | jsonformer |
|---|---:|---:|---:|---:|---:|---:|
| JSONSchemaBench-test | 1/1 | 1/1 | 1/1 | 1/1 | 0/1 | 0/1 |
| original_headroom44 | 13/15 | 10/15 | 14/15 | 13/15 | 9/15 | 7/15 |
| mdonigian | 23/24 | 24/24 | 24/24 | 24/24 | 9/24 | 9/24 |
| benchson | 22/23 | 21/23 | 17/23 | 22/23 | 17/23 | 1/23 |
| authored_contract_stress | 9/9 | 7/9 | 9/9 | 9/9 | 4/9 | 0/9 |

## schema origin

| Stratum | ours_local_masks | plain | xgrammar | xgrammar_any_order | llguidance | jsonformer |
|---|---:|---:|---:|---:|---:|---:|
| original | 59/63 | 56/63 | 56/63 | 60/63 | 35/63 | 17/63 |
| authored | 9/9 | 7/9 | 9/9 | 9/9 | 4/9 | 0/9 |

## task origin

| Stratum | ours_local_masks | plain | xgrammar | xgrammar_any_order | llguidance | jsonformer |
|---|---:|---:|---:|---:|---:|---:|
| authored_prompt | 25/27 | 20/27 | 26/27 | 25/27 | 13/27 | 7/27 |
| original | 43/45 | 43/45 | 39/45 | 44/45 | 26/45 | 10/45 |

## selection group

| Stratum | ours_local_masks | plain | xgrammar | xgrammar_any_order | llguidance | jsonformer |
|---|---:|---:|---:|---:|---:|---:|
| anchor15 | 15/15 | 13/15 | 15/15 | 15/15 | 8/15 | 6/15 |
| original_semantic_contract | 11/12 | 12/12 | 12/12 | 12/12 | 7/12 | 2/12 |
| original_headroom44 | 6/8 | 5/8 | 7/8 | 6/8 | 5/8 | 4/8 |
| targeted_contract_stress | 16/16 | 14/16 | 16/16 | 16/16 | 4/16 | 5/16 |
| additional_original_semantic | 20/21 | 19/21 | 15/21 | 20/21 | 15/21 | 0/21 |

## Timing on mutually valid tasks only

baseline time / our time; >1 means ours faster. Ratio of sums weights by elapsed work; median ratios weight tasks equally. Ties require exact measured equality.

| Baseline | Paired tasks | Ours faster / slower / ties | Ours total s | Baseline total s | Ratio of sums | Median task ratio |
|---|---:|---:|---:|---:|---:|---:|
| plain | 61 | 21/40/0 | 521.781 | 383.519 | 0.735 | 0.855 |
| xgrammar | 62 | 49/13/0 | 524.042 | 657.349 | 1.254 | 1.702 |
| xgrammar_any_order | 66 | 49/17/0 | 636.955 | 704.462 | 1.106 | 1.633 |
| llguidance | 38 | 31/7/0 | 316.794 | 415.467 | 1.311 | 1.428 |
| jsonformer | 17 | 4/13/0 | 62.722 | 84.567 | 1.348 | 0.718 |

## Budget failures

- D13 / llguidance: TOKEN_LIMIT_EXCEEDED
- benchmark-stress-29 / xgrammar_any_order: TOKEN_LIMIT_EXCEEDED
- B-kb_899_Normalized / xgrammar: TOKEN_LIMIT_EXCEEDED
- B-kb_899_Normalized / llguidance: TOKEN_LIMIT_EXCEEDED
- B-kb_1028_Normalized / xgrammar: TOKEN_LIMIT_EXCEEDED
- B-kb_1028_Normalized / llguidance: TOKEN_LIMIT_EXCEEDED
- B-o60309 / xgrammar: TOKEN_LIMIT_EXCEEDED
- B-o60309 / llguidance: TOKEN_LIMIT_EXCEEDED
- B-o30146 / ours_local_masks: HOLE_LIMIT_EXCEEDED
- B-sp_18_Normalized / llguidance: TOKEN_LIMIT_EXCEEDED
- B-kb_1050_Normalized / xgrammar: TOKEN_LIMIT_EXCEEDED
- B-kb_1050_Normalized / llguidance: TOKEN_LIMIT_EXCEEDED
- B-kb_835_Normalized / xgrammar: TOKEN_LIMIT_EXCEEDED
- B-kb_835_Normalized / llguidance: TOKEN_LIMIT_EXCEEDED

## Our compiler rejections

- T20 / ours_local_masks: Unique item domains containing arrays are outside the initial policy
- benchmark-stress-31 / ours_local_masks: oneOf branches lack a proved type, required-tag or closed-key partition
- benchmark-stress-40 / ours_local_masks: oneOf branches lack a proved type, required-tag or closed-key partition

## Our invalid successes

None observed.

Full JSON retains all per-task timing pairs, no-document outcomes, and source hashes. Budget failure classification uses the explicit error-code markers listed in JSON; it does not infer nontermination from latency.
