# Context admission audit — December 9, 2026

The final cohort's 45 context refusals per model must not be interpreted as 45 intrinsically infeasible tasks. Inspection of the saved certificates identifies two sources of overestimation. No admission code or GPU measurements were changed in this audit.

## Generic prompt envelope overcharges static branches

In implementation/preserved_context_admission.py, static_question_bounds excludes multiply referenced procedures and branch-choice prompts. PreparedPromptEnvelope then charges generic renderer/metadata envelopes for these paths. fully_static_prompts is an all-or-nothing switch for exact framed tokenization; one dynamic hole disables that path for the whole request.

Concrete Qwen8 evidence, M-eval-277: 11 maximum holes, 305114 required tokens. The same /plan_id VALUE has answer allowance 12 tokens in both branch records, but prompt charges of 506 (rendered-static) and 28539 (generic). M-eval-283 has 11 maximum holes yet 228071 required tokens; /fly_id is charged 504 versus 25224 prompt tokens. These differences arise from envelope coverage, not measured rendered prompt length. They establish excessive accounting, not by themselves a proof that the complete worst-case request fits.

Fourteen of the 45 refused tasks have at most 100000 modeled holes (in fact the observed smaller group is 11–125). They should be the first targets for path-sensitive render/tokenize certification. Shared procedures need separate source-projection/path contexts; do not simply remove the eligibility check and tokenize one exemplar for every call site. Enumerate or bound every reachable menu subset, encoding, and acknowledgment.

## Open-object expansion multiplies worst-case navigation

Thirty-one of the 45 refused tasks have more than 100000 modeled holes. M-eval-088 has 1118474 holes and a 14739177468347802925-token bound. Its source schema leaves additionalProperties enabled. The completion policy bounds arbitrary nested extra values, while context_plan expands their possible per-field interactions. PreservedPromptAdmission additionally charges exclusion lists against the entire document byte envelope for each eligible hole. The token policy converts the hole token budget to a conservative maximum wire envelope; that envelope is then reused for dynamic path/exclusion accounting. This is not an observed token sequence.

Open properties are semantically legal. Silently setting additionalProperties=false, lowering hole limits, clipping the certificate to the context window, or removing rejection is not a valid fix. Audit local reachable exclusions and dynamic key lengths under the tokenizer's actual token budget. If all permitted execution paths truly cannot fit, retaining a refusal is necessary unless the generation policy is explicitly changed.

## Required validation before changing admission

Keep all user limits in tokens, preserve prompt rendering and token choices, and retain pre-generation rejection. Add a shared-procedure/conditional-path regression; compare compiled prompt bounds to the actual unchanged renderer across all reachable static branches. Exercise adversarial token selection at below/exact/above context boundaries and full hole budgets. Re-audit all 60 schemas with both pinned tokenizers locally before another GPU session. A tighter estimate is not sufficient unless it remains a valid upper bound.

Historical raw results remain immutable. Current evidence establishes an admission-coverage defect in the accounting strategy; it does not establish an unsafe acceptance or prove all 45 requests feasible. Broader correctness gates remain 3/7.
