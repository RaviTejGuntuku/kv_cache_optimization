# Checked Draft-06 compatibility

Implemented 2026-11-26. Draft-06 uses the typed legacy adapter shared with Draft-07, retaining an explicit dialect case. It preserves mathematical integer semantics, numeric exclusive bounds, boolean schemas, field-presence dependencies, legacy reference siblings, named identifiers and bounded static recursion. The source schema is retained unchanged.

`if`/`then`/`else` are not interpreted as Draft-07 conditionals when supplied in Draft-06. They reject explicitly, as do other unsupported later-draft keywords, tuple adapters and richer schema dependencies. Referenced targets under extension containers receive the same checks. This is a checked subset, not full Draft-06 support.

Twenty focused Draft6/Draft7/anchor/unversioned/reference-diagnostic tests passed. Recursive alternatives are tested by replaying native branch indices and validating generated values against Draft6Validator; the generic fixture branch oracle cannot independently resolve recursive references into a root schema.

Original44 recompilation is recorded in `experiments/results/pilot_20261126_headroom44_draft6`. Removing a dialect blocker is not counted as whole-schema acceptance unless compilation completes.
