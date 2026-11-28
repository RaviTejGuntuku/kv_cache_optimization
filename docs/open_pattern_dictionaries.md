# Open pattern-key dictionaries

Implemented 2026-11-26. A dictionary can now have disjoint pattern key languages plus an `additionalProperties` value domain (including the default unrestricted domain). The compiler constructs the extra-key language by subtracting every pattern language from all canonical JSON strings. Patterns with impossible value domains are still subtracted: additionalProperties must not rescue a key forbidden by its matching pattern.

The existing native dictionary engine selects an available domain, masks a fresh key, generates its value, and tracks emitted keys and remaining bytes. No runtime SAT/SMT, regex recompilation, duplicate-repair retry or general intersection is introduced. Empty dictionaries remain possible when the schema allows them. Source-level pattern overlaps remain rejected, even when value constraints happen to agree.

The artifact also carries an exact key-schema description for each domain. Extra-key prompts and choices include the negated union of the pattern predicates, while the runtime enforces the precompiled DFA. This metadata does not invoke a general schema validator during generation. Older artifacts retain their pattern-only fallback description. Fixture steering uses the metadata only to select diagnostic answers, not to repair model output.

Named/required fields combined with pattern dictionaries, counts and other unimplemented interactions still reject explicitly. This change does not claim those constructors are complete.

Evidence: original headroom stress27 (iAgree) and stress33 (lookup dictionary) now compile unchanged. Together with the legacy/portable adapters, original44 acceptance rises from22 to26; historical constrained-failure acceptance rises from9 to11 of29. These are compilation counts, not model-completion counts. The final artifact-hashed audit is `pilot_20261126_headroom44_open_pattern_metadata`; the earlier `open_patterns` run predates the richer prompt metadata.
