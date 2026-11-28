# Task39 — MIBiG biological cluster

Source: `experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-39.schema.json`, Draft07. The native program supplies required changelog/cluster keys, requests typed JSON array/object subtrees and invokes handwritten ordinary-Python completed-value checks. Root comments remains an optional native string choice. No schema reader, generic interpreter, native algorithm patch, repair or retry occurs during generation.

| Requirement family | Handwritten completed-value encoding |
|---|---|
| Nonempty changelog; closed item records and version pattern | check39_changelog |
| Closed cluster and seven required fields | _39_cluster |
| biosyn_class enum, nonempty compounds, known optional types | Explicit arrays/enums/property checks |
| Active requires nonempty publications | Status-dependent branch |
| Retired requires nonempty reasons; other statuses forbid reasons | Status-dependent required/negated presence checks |
| Closed compounds, activities, moieties, targets and numeric mass bound | _39_compound / _39_chemical_activity |
| Exact publication and database-ID oneOf patterns | Actual count of matching handwritten Python patterns |
| Genes/domains/location bounds/substrates/functions/extra genes/operons | Explicit nested closed-record functions |
| Original substrate publications misspells itmes | Array type retained; items remain unrestricted |
| Original required beside annotations array | Does not invent an item id requirement |
| Loci integer bounds, enums, accession pattern | Exact handwritten pattern, including asymmetric anchoring |
| NRP modules, evidence enums, modifications and structures | _39_nrp / _39_nrp_module |
| Proteinogenic boolean versus amino-acid membership | Positive and negative membership equivalence |
| Polyketide synthases, iterative/module/trans_at structures | Explicit required fields, lengths, bounds and enums |
| RiPP precursors/crosslinks, saccharide subclusters, terpene records | Explicit nested type and required-field checks |
| Python Unicode digits and final-newline $ behavior | Python re.search on decoded values, matching the oracle |
| Date-time formats | Nonasserting, matching oracle policy |

JSON syntax, native container types, root scaffold/comments choice and canonical key uniqueness are prefix constrained. Biological assertions are **completed-subtree terminal enforcement**, not claimed as prefix masks. Failure raises `ManualConstraintDeadEnd` at changelog or cluster; raw partial survives and the request counts as failed. There is no retry, validator feedback or output repair. Required-key order and shared canonical serialization preserve allowed decoded values and optionality.

Original-validator positive/negative probes agree on active/retired conditions, Unicode publication numbers/newlines, annotation id omission, typo-unconstrained publication items, asymmetric accession matches, RiPP empty core arrays, PK length bounds and both amino-acid conditional branches. Native CPU root positive/negative fixture is included in test_manual_lmql_terminal_c.py. No GPU result.


Child calls use the standard native SDK with full current PREFIX, same model, output_writer and max_len. The parent emits returned suffixes once. Post-migration terminal-control CPU fixtures pin child values through native fixture queries, retain all handwritten checks, and verify positive output plus explicit failed attempts with nonempty raw partials. Native JSON primitives have separate shared tests; fixture narrowing is absent from saved generation programs.
