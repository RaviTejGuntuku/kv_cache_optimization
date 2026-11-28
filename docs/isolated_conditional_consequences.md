# Deterministic consequences for isolated finite controllers

The compiler now intersects then/else constraints with the base schema after selecting a finite scalar controller value (or absence). Consequences may constrain value domains, add required fields, and apply supported deterministic object/array assertions. The common and branch-local additionalProperties scopes remain separate during exact intersection. Impossible branches are removed AOT; all feasible controller alternatives remain available.

Controller-property rewrites and same-instance conditional/applicator composition remain rejected. Missing intersection constructors are explicit, not weakened constraints. Presence-only consequences retain their prior semantics, including optional-controller guard truth and budget/profile accounting.

Fourteen focused conditional/numeric/choice tests passed. Exhaustive small candidates exercise string lengths, item counts, absent controllers and closed-object scope. The unchanged HE Haptic schema now compiles, raising the original44 result to30/44 and historical constrained-failure acceptance to15/29. This is compilation/CPU evidence, not a model-generation result.
