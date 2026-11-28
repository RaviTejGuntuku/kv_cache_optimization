# Finite controller guard evaluation

An isolated conditional can test a declared finite scalar controller using type, const/enum, numeric bounds/multipleOf, string length/regular pattern, or local negation of these assertions. Guard annotations and an object type declaration are accepted. A presence-only guard is supported for a finite declared controller. Literal true/false guards reduce deterministically without requiring a controller.

The compiler evaluates guard truth for every feasible controller value AOT. Optional absence remains separate: a properties-only test is true on absence; requiring the controller makes it false. Each selected consequence is intersected with the pinned-controller base schema before lowering. The model still sees feasible controller alternatives, not a Cartesian enumeration of unrelated choices. Runtime dispatch follows the selected certified continuation.

Controller rewrites, predicate applicator composition, cross-controller interactions and unsupported recursive predicate/consequence constructions remain explicit errors. This is an extension of local predicates, not support for arbitrary conditional networks.

Seventeen focused predicate/consequence/benchmark/task tests passed. Oracle probes cover mixed scalar domains, numeric tests, regular-string tests, negation, presence, absence, constant guards, branch consequences and retained composition rejection.
