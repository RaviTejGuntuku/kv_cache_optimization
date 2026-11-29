# Shared DFA leaf emission: local compiler checkpoint

The remote GPU compiler remains unchanged. This is a local artifact-storage optimization using existing v34 procedures and call nodes; it changes neither the accepted schema language nor runtime code.

On one synthetic closed object with 32 numeric and 32 regular-string fields, artifact bytes fell from **1,683,426 to 114,149 (93.2% smaller)**. Both frozen-before and new compilers produced the same 557-byte JSON output. Single observed compilation times were 0.361s and 0.295s; these are smoke measurements, not a performance benchmark. Full source, profile, hashes, results and compressed artifacts are included.

Sharing uses identity of the entire immutable prepared numeric/string record, preserving constraints and metadata. The first occurrence remains inline; subsequent occurrences share one procedure, leaving at most two payload copies per repeated domain. Embedded dictionary-key/canonical domains are unchanged. There is no global cache or new artifact format.

Validation: native compiler suite passed; 7 focused shared-emission/procedure runtime tests and 65 numeric, string, session, reference, array and conditional regressions passed. Tests compare all model handoffs, successful output, invalid values, tight output budgets, and malformed procedure calls. Nonrecursive leaves execute with `max_recursive_calls=0`: procedure lookup preserves runtime nesting and byte budgets and introduces no recursion cutoff.

CloudFormation was **not rerun**. Its earlier 13 GB emission failure remains unresolved until a separately observed whole-schema recheck. This optimization targets that repeated-payload hotspot but is not evidence of acceptance yet.
