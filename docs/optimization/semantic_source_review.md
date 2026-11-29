# Source-grounded review of the 27 semantic failures

Scope: original targeted60, Qwen3-8B, reasoning off, repetition index 2, resident
artifact. Reviewed source text and emitted output for every originally labeled
ours semantic_fail task. This is analysis, not a score update or blinded
adjudication. Raw outputs and current scores remain unchanged. Other repetitions
must be matched by output hash before reusing these conclusions; see
[the full evidence index](semantic_failure_evidence.json).

## Findings that change the next experiment

- Map omissions often happen AFTER the model says include: it immediately chooses
  finish object with zero keys. Presence questions alone do not explain these.
- M-eval-286 is not numeric-only: it also invents 118 g from an 11.8% Brix source
  that supplies no mass. Of the earlier five numeric-only examples, only four
  remain unambiguously numeric-only: M267, M418, M434 and T10.
- T11 is not a clean factual-failure fixture. Its exact reference identifier and
  class sequence are not prescribed. The short class range is questionable, but
  a categorical failure requires a defined bin interpretation.
- Explicit false/null values are data, not necessarily absence. Conversely,
  equivalent field placement or duplicate identical selectors do not automatically
  create new factual errors in schema-independent semantic scoring.

## Per-task assessment

Observed means source/output/decision evidence, not proof of causal mechanism.
Confirmed numeric and capacity mechanisms refer to the existing CPU/trace
[root-cause investigation](../../experiments/analysis/notes/targeted60_semantic_root_causes.md).
The last column proposes tests; it does not claim measured improvements.

| Task | Exact source fragment(s) | Source-grounded conclusion | Mechanism and confidence | Next controlled test |
|---|---|---|---|---|
| B-kb_1028_Normalized | “example.com/created-by=admin”; “environment=production”; “encrypted=true” | Empty metadata dictionaries, null topology and null encryption lose explicit facts, including the two supplied zones. | Observed include→finish-empty maps and include→null topology choice; interface causation unproven. | Direct dictionary/prefix filling; separate absent/null/value decisions. |
| B-kb_1095_Normalized | “HTTPS endpoint **/validate**”; “label **app=myapp**”; “**apps** API group, version **v1**” | Endpoint/selector omitted; first rule uses wrong API group and extra API version. Duplicate identical namespace predicates are redundant, not independently contradictory. | Omission plus cross-field confusion: admission-review versions appear in resource rule. | Prefix nested records; whole simple lists; retain field-specific context. |
| B-kb_159_Normalized | “app=example-csi-driver”; “Example CSI driver for testing”; “**podInfoOnMount** is **false**” | Label/annotation maps empty; explicit false flag omitted. | Observed include→finish-empty maps; separate presence omission. | Source-aware map continuation and false-value extraction control. |
| B-kb_451_Normalized | “host **example.com**”; “**frontend** service, which listens on the **http** port” | Host and frontend port absent. Resource.name retains frontend identity, so alternative placement alone is not an additional factual loss. | Optional omission and alternate representation; cause unproven. | Prefix whole record; source-semantic scoring independent of backend layout. |
| B-kb_47_Normalized | “path **/audit** on port **443**” | Port retained, endpoint omitted. | Optional presence omission. | Source-aware presence versus prefix under same source and sampling. |
| B-kb_859_Normalized | “self‑link of **/apis/rbac.authorization.k8s.io/v1alpha1/rolebindings**”; “group **system:masters**” | Root self-link, member kinds/API versions, annotation and second subjects omitted; root metadata copied into first member. Leading namespace space is representational, not necessarily another factual failure. | Omission plus hierarchy misbinding; context-scope explanation is a hypothesis. | Prefix nested list; inspect source entity binding across root and member fields. |
| B-kb_899_Normalized | “pod overhead of cpu 150m, memory 256Mi, and ephemeral‑storage 1Gi”; “environment=production and team=devops” | Explicit map entries and toleration value omitted despite their containers being included. | Observed include→finish-empty for podFixed, labels and annotations. | Direct map filling instead of generic add-field question. |
| B-kb_95_Normalized | “example.com/created-by=admin”; “rbac.example.com/aggregate-to-example=true” | Annotation/selector omitted. Combined permission rule retains some source text; cardinality alone cannot establish semantic failure without application-rule semantics. | Empty-map choice and collapsed rule representation. | Map-prefix extraction; assess permission meaning separately from reference layout. |
| B-kb_97_Normalized | “label **app=myapp**”; “description=Provides read access to pods and services”; “rbac.example.com/aggregate-to-read-pods=true” | Three explicit values omitted in empty maps; list metadata also copied into member without source support. | Premature map finish and hierarchy misbinding. | Prefix dictionaries; verify source facts rather than token reduction from empty maps. |
| B-o60293 | “full list of permitted JSSE cipher suites”; “virtual networking is disabled”; “**PLAINTEXT** security protocol with SASL mechanism **GSSAPI**” | Cipher string cut mid-name; explicit flags and Kafka values omitted. Exact secret names are not given, so reference-specific secret-name failures remain ambiguous. | 256-wire-byte forced closure confirmed; other omissions are separate decisions. | Increase declared capacity and replay, then presence/prefix ablation; capacity fix alone does not solve entire task. |
| M-eval-052 | “Speleothem count averaged 320.0 features per kilometer”; “142.3 mg/L”; “If a value is present in the text, include it” | Both measurements omitted despite explicit inclusion instruction. | Observed omission with negligible mask interference; not proof of absent context. | Source-aware presence versus prefix. |
| M-eval-176 | “the loft_cohort is Brighton-Valley-2026” | Output value is loft_cohort, the field name itself. | Wrong framing/content; conflicting document/hole instructions remain a hypothesis. | Prefix after key colon versus cleaned hole instruction. |
| M-eval-179 | “Coupe A-47”; “approximately 310.0 cubic meters” | 310.0 perturbed. “ Coupe A-47” still identifies the same coupe; exact-reference mismatch on designation alone is not a proven factual error. | Numeric mechanism plus representation ambiguity. | Numeric fix replay; symmetric identifier-equivalence rubric without repairing output. |
| M-eval-219 | “Dating methods applied included biostratigraphy, radiocarbon and paleomagnetism” | argon-argon replaces radiocarbon. Notes paraphrase retains C12 identity. | Index remapping/uniqueness interaction is plausible, not yet causal. | Direct enum literals/list versus stable indices; trace blocked tokens. |
| M-eval-262 | “seven skid trails”; mitigation clauses beginning “scheduling”, “installing”, “performing” | Seven action slots emitted; only first three contain source measures, remaining four empty. | Observed count7 then irrevocable seven slots; likely count bound to trails. | Whole simple-list hole or incremental continuation. |
| M-eval-267 | “2100.5, 2098.0, 2110, 2105.25 and 2099.75” | 2098.0 becomes 2098.000000000001; remaining measurements retained. | Shared numeric spelling mechanism strongly implicated; task-specific replay pending. | Equivalent decimal completion and model replay. |
| M-eval-286 | “specific gravity of 1.050”; “initial Brix of 11.8%”; “pressed apple-pear juice” | Gravity perturbed AND unsupported sweetener_mass_g118 added. Concentration does not determine mass without amount/density. | Numeric defect confirmed; separate include decision and invented118 observed. | Numeric fix plus evidence-aware optional field handling; no Brix-to-mass assumption. |
| M-eval-304 | “she cleaned the protein skimmer and replaced filter media”; “no offset recorded” | Maintenance notes omitted. Ours correctly omits second offset; absence must not become zero, as in baseline outputs. | Optional prose omission. | Source-aware prose extraction with absent-versus-zero control. |
| M-eval-324 | “pH values of 5.8, then 3.6 and finally 3.2”; “set to 22.0 °C” | Final3.2 omitted;22.0 perturbed. | Wrong collection length plus numeric mechanism. | Whole/incremental-list ablation and numeric replay independently. |
| M-eval-418 | “longitude -74.0060” | Output -74.00600000000001 perturbs measurement. | Numeric spelling mechanism strongly implicated. | Source-spelling acceptance and model replay. |
| M-eval-434 | “spring tension of 12.0 newtons” | Output12.00000000000001 perturbs measurement. | Numeric spelling mechanism strongly implicated. | Source-spelling acceptance and model replay. |
| T03 | “User 001 ... holds the **admin** role” | First role omitted; second member retained; third unspecified role appropriately absent. | Optional presence inconsistency. | Positive/absent facts in same array, source-aware presence versus prefix. |
| T09 | “CU-01 ... riparian_buffer”; “CU-02 (8.0 ha)”; “Measured slopes average 12.5% (max 22%)” | All unit retention/slopes omitted and CU-02 area perturbed. | Optional subobject omission plus numeric defect. | Nested record prefix and numeric replay; check all three units. |
| T10 | “flow_rate_L_min = 15.0” | Output15.00000000000001 is an exact-number deviation. | Numeric spelling mechanism strongly implicated. | Equivalent15.0 completion and model replay. |
| T11 | “042581 (include in harvest_plan_id and boundary_ref as appropriate)”; “Use reasonable integer class breakpoints” | 042581 is defensible; exact10,20,...60 is not prescribed. Ours10,15,...35 may poorly represent10–60, but terminal-open-bin interpretation is unspecified. | Count6 then local progression observed. Failure label depends on unstated bin interpretation. | Define acceptable-bin semantics or mark uncertain; holistic list test without reference-only sequence requirement. |
| T14 | “measurements.pH: 7.2 (record as a string)” | Explicit pH omitted while other measurements retained. | Nullable optional field omission. | Explicit null/absent/value controls, source-aware presence versus prefix. |
| T17 | “notes = null”; “required: sample_events”; “Routine morning sample; water clear.” | First notes, explicit second null and literal property required omitted. Property required is data, distinct from schema keyword. | Observed three PRESENCE0 decisions; keyword confusion is only a hypothesis. | Prose/null/string presence controls; distinguish missing from explicit null. |

## Direct decision evidence

- B-kb_1028: annotations/labels PRESENCE1 then CHOICE0 (finish object);
  allowedTopologies PRESENCE1 then CHOICE1 (null).
- B-kb_159: includes annotations/labels, then finishes both empty.
- B-kb_899: includes podFixed and both entries' annotations/labels, then finishes
  these maps empty despite explicit source entries.
- M-eval-286: sweetener_mass_g PRESENCE1 then VALUE118. No source mass is given.
- T17: both notes paths and /required receive PRESENCE0.
- T11: COUNT6, followed by10,15,20,25,30,35. This demonstrates commitments,
  not causal justification for the choices or definitive source invalidity.

## Provenance and limitations

Two existing passing controls were also checked against source, rather than
assuming the scorer is correct:

- M-eval-140 retains the exact inspection/vessel/inspector IDs, measured7.35 and
  2.7, ultrasonic certification, RAD987654 valid through2027-12-31, and the full
  source structural note. No unsupported source fact was found in this output.
- T19 retains HS-04217, ML-3A7B,87.5%, storage−18°C/12%, and all three batches
  with the correct IDs, counts, collection years and physiology categories. This
  is a useful successful list/enum control against regressions from new interfaces.

The separate [context audit](context_audit.md) reports all7,198 saved calls
retained source context with verified prefix/prefill accounting. Therefore the
observed errors above should not be explained as source text absent from input.
Attention to that context and decision framing remain model-dependent hypotheses;
saved input/KV accounting alone cannot prove how the model used the information.

Sources, outputs and decoded calls are in
experiments/results/20261129_targeted60_l40s/report/tasks/ID.json. The record
selected has system=ours, condition=resident, repetition=2. Its source field names
the original evaluation under the frozen result root. The parent evidence index
retains output hashes and repetition/cache distinctions; conclusions here must not
be transferred to differing outputs. No reference-only failure was silently passed,
no scores were changed, and these observations do not establish the effectiveness
of the proposed interface changes.
