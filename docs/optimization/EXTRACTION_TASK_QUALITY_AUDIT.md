# Extraction task quality audit: original60 Benchson tasks

This is a **task/scoring audit independent of which system wins**. It covers all13 Benchson tasks in original60, including the difficult Kubernetes cases. It makes no edits to tasks, references, rubrics, raw outputs, or adjudications. It does not claim that all residual failures are benchmark defects.

## Provenance and checks

- Re-downloaded the pinned [Benchson create/test dataset](https://huggingface.co/datasets/aviv1ron1/Benchson/resolve/7962b0947f7d96eb3a0e6b9b928d939c7f3061a6/create/test.jsonl) with certificate verification. SHA-256: `fd00290eec86a10495f93532770857511b87a9666253e210b612f6f87cd524dd`;150 records.
- **13/13 stored upstream_record objects exactly match the pinned upstream records.** All13 schema/reference objects equal their parsed upstream values; all13 source descriptions equal the text supplied in the local task manifest. These issues were not introduced by our task conversion.
- **13/13 reference documents validate with the project's validator policy.** Therefore this audit found no reference-schema contradiction under that policy. This is not a claim of Kubernetes API acceptance or stronger format-assertion conformance.
- Local evidence: `experiments/specs/targeted_semantic60/tasks.json`, its embedded upstream records, `semantic_rubrics.json`, and `implementation/targeted_semantic_scoring.py`.

Upstream describes content-grounded generation and reports reference-field fidelity separately from schema compliance. It generates reference JSON first and checks descriptions using another model. Such a check establishes recoverability by that model, not a formal proof that every field is uniquely specified. See [Benchson benchmark methodology](https://github.com/BenchsonTheJsonBenchmark/benchson/blob/main/BENCHMARK.md). The online documentation/code are current upstream context, not assumed to be our frozen local scoring implementation.

## Confirmed discrepancies and scoring limitations

| Finding | Concrete evidence | Symmetric scoring consequence |
|---|---|---|
| **Undeclared identifier typography normalization** | B-kb_97 source names `example‑clusterrole` with U+2011; reference uses ASCII `example-clusterrole`. B-kb_859 similarly has `pod‑reader` and `cluster‑admin` in prose, versus ASCII hyphens in reference. | Literal source copying and reference equality disagree at the character level. This is a confirmed transcription difference, **not** proof the task is unsolvable: domain conventions suggest ASCII names. Review this specific normalization symmetrically; do not silently excuse unrelated identifier substitutions or globally strip punctuation. |
| **Dates normalized from typographic prose** | B-kb_899 source dates use nonbreaking hyphens (e.g. `2023‑11‑15T08:30:00Z`), while reference timestamps use ASCII hyphens. B-kb_1028 similarly normalizes its creation/managed-fields timestamp. | Copy-exactly guidance is too literal for these source strings; timestamp extraction must normalize typography. This is legitimate interpretation but should not be confused with inventing dates. |
| **Upstream fidelity ignores unsupported additions** | Upstream scorer traverses reference leaf paths and checks equality; output-only fields are ignored. Thus an otherwise exact B-kb_831 reference plus `target.value:"75%"` retains full upstream semantic fidelity, despite its documented alternative target semantics. | Upstream fidelity measures recall of reference facts, not complete factual correctness. Our source-audit criterion also checks unsupported additions, so the scores must be named differently. Apply that extra-content rule equally to all systems. [Upstream scoring implementation](https://github.com/BenchsonTheJsonBenchmark/benchson/blob/main/src/evaluations/metrics.py). |
| **Upstream arrays compared positionally** | B-kb_97 verbs/resources and B-kb_1095 selector `values:["prod","staging"]` encode memberships, while reference-leaf traversal uses array indices. Reversing a set's order can change reference-fidelity despite identical membership. | Do not mistake set-order differences for false facts. Conversely B-kb_1095 explicitly requests AdmissionReview versions **v1 then v1beta1**, so this array is ordered. Local rubric already uses `order_review` for many Kubernetes arrays and `ordered` for admissionReviewVersions; it does not blindly inherit every upstream ordering penalty. |

## Genuine underspecification and domain-dependent interpretation

| Task | Ambiguity or hidden assumption | What to do with an output |
|---|---|---|
| **B-o60293** | Source disables virtual networking without naming a network. Reference still includes `virtual_network_name:"dcos"`, the schema default. Source says inactive JAAS/keytab/krb5 secrets are present but does not specify exact secret names; reference uses schema defaults `jaas`, `__dcos_base64___keytab`, `krb5`. These fields are optional; no instruction says to materialize every default. | Reference-compatible defaults are reasonable, but not uniquely source-forced. Missing/defaulted inactive fields need source-policy review, not automatic claims of factual contradiction. Do **not** excuse absent bootstrap server, cipher suite list, counts, or enabled/disabled flags that are explicitly supplied. |
| **B-kb_95** | Wording says core API group and “empty apiGroups”; reference encodes `[""]`, not `[]`. The domain meaning is an array containing the empty group name. | `[]` is plausibly prompted by careless wording, but means a different set. Check schema description and request intent; classify this as a source-wording trap rather than equating every empty collection with the desired group. B-kb_97 more clearly says core group is the empty string. |
| **B-kb_859** | ServiceAccount subject omits apiVersion in reference, while its schema description supplies default `v1`; source also omits that field. | Adding `apiVersion:"v1"` is domain-supported defaulting, not automatically hallucination. Adding nonempty namespace to a User/Group, by contrast, conflicts with the field description and is not harmless extra content. |
| **B-kb_1095** | Source expresses all operations as `(**)` in surrounding Markdown; reference uses `"*"`. The schema description explicitly identifies `*` as the wildcard. | Use semantics plus the field description. Literal `"**"` is not the intended wildcard, but the typography is a source-quality issue. No need to rewrite the frozen task to document it. |
| **B-kb_159** | Source annotation says “Example CSI driver for testing.” including sentence punctuation; reference omits the terminal period. | A final period in descriptive annotation prose should be source-reviewed as harmless, not treated like a changed identifier. Do not extend that relaxation to registry names, IDs, or resource versions. |

`default` annotations explain the reference choices above; they do not establish an instruction to fill every optional default. These cases are underspecification, not a reason to replace the reference wholesale or declare every alternative correct.

## Difficult tasks with no demonstrated defect

- **B-kb_451:** source clearly gives host example.com, /api→api-service:8080 with Prefix, and /→frontend:http with ImplementationSpecific. Empty paths, schema-text leakage, or missing backends remain real answer failures. Numeric-versus-string service ports are explicitly distinguished by source.
- **B-kb_831:** cpu, Utilization and75% are clearly specified. The source and schema descriptions distinguish utilization from an absolute quantity; adding a second target kind is not licensed by a permissive structural schema.
- **B-kb_47:** level RequestResponse, the two named stages, service endpoint/namespace/port, CA bundle, qps10 and burst15 are explicitly stated. The local schema says stages are those for which events are created; there is no omitStages inversion here.
- **B-sp_266:** user/session IDs, index42, LOCAL_STORAGE and absent previous session are explicit. A changed ID or present previous-session string cannot be attributed to benchmark ambiguity.
- **Calendar event:** title, date, clock time and location are explicit. Whether the time string also satisfies a chosen format-assertion policy is a separate conformance issue; do not count schema-format policy differences as missing event facts.
- In the larger Kubernetes lists, named objects, supplied label/annotation pairs, endpoints, numeric limits and list cardinalities are predominantly explicit. Empty lists/maps are not validated as semantically correct by the smaller typography/default ambiguities above.

## Important local grading limits

The local scorer checks reference list lengths before its array-specific rules. This is defensible for explicitly enumerated records, but cannot decide whether a compound prose action may be split into two list entries or whether user-authorized bins may differ. The earlier M262 and T11 source reviews demonstrate this limitation outside Benchson. Likewise, arbitrary descriptive strings can be valid paraphrases. These are reasons for source review, not automatic global leniency.

Distinguish three reported axes: (1) formal schema conformance under the declared validator policy; (2) deterministic reference-fact checks; (3) exact-output source adjudication. Keep automated and adjudicated outcomes visible. Do not call reference equality the unique semantic oracle, and do not use baseline agreement as a substitute for the source.

## Recommended experimental handling

1. Keep frozen inputs and current GPU cohort unchanged. Publish these task-quality notes alongside results.
2. For disputed outputs, preserve their hashes and state the specific source/schema evidence; apply each interpretation to historical controls and new outputs alike.
3. Report sensitivity for typography normalization, optional default materialization, and unordered memberships. Exclusions, if later chosen, must use a task-quality rule independent of which engine wins and show both full-cohort and restricted-cohort results.
4. Do not infer that13 valid reference documents imply13 uniquely determined answers. Also do not infer that a handful of ambiguities explains all semantic failures.

No new passes, failures, exclusions, or rubric edits were applied by this audit.
