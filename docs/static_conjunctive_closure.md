# Static evaluated-location analysis

A typed AOT pass records object coverage as all keys, a known set of names, or unknown; array coverage is all items, a known prefix length, or unknown. Deterministic conjunctions union known names or extend the covered prefix. Explicit additional-property/item rules cover all relevant locations on a successful instance. Constant contains predicates have exact coverage; variable matching, conditional and alternative-dependent annotation sets remain unknown unless another rule already covers every location.

Analysis uses original scopes before intersection. For a known partial coverage set, the compiler adds a separate closing assertion whose named fields or prefix positions admit everything and whose remaining-key/item rule is the original unevaluated constraint. Existing conjuncts retain their own additional-property/item scopes. If all locations are already evaluated, the unevaluated assertion has no effect and can be removed. Unknown coverage remains explicitly unsupported.

Modern reference siblings require the same care: unevaluated rules stay outside the conjunction of the referenced assertions and ordinary siblings. Moving them into the sibling-only conjunct incorrectly excludes values evaluated by the reference. Both nonrecursive resolution and recursive AST decoding preserve this placement; unknown recursive coverage remains unsupported rather than guessed.

Twenty-five focused closure, annotation, conditional and legacy tuple tests passed. Probes cover closed and typed remaining-key/item rules, extended objects, nested conjunctions, static references, original closed scopes, constant contains, and retained rejection of branch-dependent annotation tracking. The referenced-object regression preserves `{x:"a"}` when the referenced schema declares `x` and its sibling closes unevaluated keys.

The primary compiler passed the full 475-test regression (381.4 seconds). The unchanged headroom44 audit remains32/44; the current PII mask replay still separates our exact-one enforcement from XGrammar’s accepted invalid probes.
