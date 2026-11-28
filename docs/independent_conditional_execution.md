# Independent conditionals without joint branch enumeration

The compiler now partitions same-object conditional groups when each controller
and every field affected by its consequences belongs to exactly one group.
The parent supplies independent property domains and required fields. Consequences
may impose local property assertions and required fields; global constraints,
controller rewrites, shared targets and cross-controller chains are not admitted
by this construction.

Each group is compiled using the existing isolated finite-controller constructor.
Unused fields and optional additional keys live in one remainder component.
Owned names are blocked from that remainder's extra-key domain. The resulting
typed `Object_merge` plan contains component procedures, not their Cartesian product.
Artifact version34 exposes this instruction; the runtime also reads versions31–33.

Runtime executes the components serially, preserves ordinary instance paths and
committed values, and combines their object bodies. It reserves the minimum body
cost of every later component before offering a choice or value hole. Empty
components contribute neither fields nor commas. Suffix reservations are computed
in linear time in the number of components; no SAT search or repair loop is used.

The runtime independently checks that component ownership sets are disjoint,
there is at most one open remainder, every component emits only its own named
fields, and the open remainder blocks all other owned keys. Conditional branch
alternatives retain their existing completion budgets and exact guard semantics.

Focused evidence includes exhaustive finite-language comparison across multiple
byte budgets, optional-controller absence, empty components, open extras, nested
objects, local dead-branch pruning, malformed artifacts, and32 independent Boolean
controllers without enumerating the2^32 joint controller assignments. Full suite
and sanitizer status are recorded separately in the MVP result checkpoint.

Also fixed in this slice: repeated property assertions can reveal exact-one
presence choices, but only for simple presence branches. Closed branches retain
their own declarations because `additionalProperties: false` depends on that
scope. Legacy `id` is annotation metadata under2020-12, not a resolution keyword.
