# Independent review of corpus acceptance discrepancies

2026-11-28. Read-only semantic triage; no compiler/runtime/source schemas or frozen
results were edited. Review scope is exactly **34 policy_acceptance_review +
2 invalid_or_dependency_acceptance_review** rows in the frozen corpus audit.

## Evidence and interpretation

- [Frozen audit metadata](../experiments/results/20261128_schema_preserving_corpus/metadata.json): compiler SHA256 `06d9a97e3ba0ce341bbb03e5521d247b666c581c9b2d52167a2d3dcc9163cfa4`, manifest SHA256 `17c85639af079a9f1c83053d6b61c394ed7a316ca654adb7a93c9c2a3df1c0ad`.
- [Original effective-schema manifest](../experiments/specs/schema_preserving_corpus/tasks.jsonl), [immutable responses](../experiments/results/20261128_schema_preserving_corpus/results.jsonl).
- [Resource contract](compiler_support_contract.md) and [structural support policy](compiler_support_policy.md). The independent syntax screen is neither a satisfiability oracle nor implementation proof.

This review follows root-reachable validation, resolves local references for
structural reasoning, and respects instance scopes. Keyword text in annotations,
unused definitions, or a nonapplicable instance type is not automatically a
constraint. The selected effective dialect is Draft2020-12: legacy dependencies
is not silently adapted; formats remain annotations. Source-dialect intentions
can differ. These meanings follow [Core](https://json-schema.org/draft/2020-12/json-schema-core)
and [Validation](https://json-schema.org/draft/2020-12/json-schema-validation).

**F — screen false positive:** a concrete semantic simplification defeats the
reported exclusion; this does not prove all generated outputs are correct.
**E — expected exact construction, regression still required:** a finite local
construction/exclusivity argument exists under the selected policy, but the
compiler must demonstrate that it implements it without losing alternatives.
**G — actual policy gap or possible unsoundness:** no supported argument, or an
observed counterexample. None is confirmed by this read-only review. This is not
permission to close E rows on the basis of acceptance alone.

**Outcome: 15 F rows, 21 E rows, 0 confirmed G rows.** All36 IDs are below.

| Case / benchmark | Class | Root-reachable semantic justification | Separating checks / remaining obligation |
|---|---|---|---|
| `open-contracting-extensions_ocds_organizationClassification_extension_release-schema.json` (SchemaBench-Complex-subset; case 146) | F | Root contains only `definitions`; nothing applies Organization to the root. Missing `#/definitions/Classification` is unreachable. The root language is unrestricted JSON. | Root null, number, string, array and object all validate; do not advertise this as successful generation of Organization classifications. Referencing the extension fragment would require the missing package. |
| `786` (SchemaBench-Escape-local; case 218) | F | `#/properties/idCotizacion` has `type:string` and `uniqueItems:true`. Uniqueness only asserts over arrays and has no effect on this string. | `"aa"` is valid for this property; do not invent character uniqueness. |
| `Github_trivial/o10026` (JSONSchemaBench-test; case 887) | F | Root is an object. Second oneOf branch requires `keys`, but allows only `expiry`/`keyValues` and forbids additional properties. That branch is unsatisfiable; oneOf reduces exactly to the first branch. | `{"key":"x","value":0}` valid; `{"keys":[]}` invalid. Remove only the impossible branch, not first-branch arbitrary values. |
| `Glaiveai2K/calculate_area_f5e0f7db` (JSONSchemaBench-test; case 1118) | F | Flagged oneOf lives inside legacy `dependencies` under dimensions. Under the selected Draft2020-12 interpretation this is an unknown annotation, not dependentSchemas. | Do not implement legacy dependency semantics or count this as an enforced oneOf/dependency interaction. |
| `eval-301` (mdonigian; case 1382) | E | One optional boolean controller `microalgae_bloom`; then requires severity and one matching sample, else forbids severity. This is not a chain. The sample predicate is a single optional numeric field. | Absence of bloom satisfies the guard. A sample missing chlorophyll also satisfies the contains predicate: properties does not require it. Test missing/true/false controllers and missing/<10/>=10 chlorophyll; preserve samples with arbitrary other allowed fields. |
| `ge-semtk_semtk_manifest_config_schema.json` (SchemaBench-Complex-subset; case 1409) | E | Step oneOf branches are closed singleton-key records: data/model/nodegroups/manifest/copygraph. Every branch requires its different key, forbidden by every other branch. | One corresponding field is valid; two branch keys invalid. Test copygraph nested requirements as well. |
| `eval-246` (mdonigian; case 1475) | F | The flagged conditional has no else and then is `{}`. Its consequence is true for every instance, so the entire conditional is a tautology regardless of the complex guard. | Independent probes of the original conditional pass both guard sides and nonobjects. Ignore comments describing stronger intentions; only the actual schema constrains generation. |
| `cognitedata_dotnet-extractor-utils_metrics_config.schema.json` (SchemaBench-Complex-subset; case 1491) | F | push-gateways items are closed by local unevaluatedProperties:false, despite lacking additionalProperties:false. Only named scalar properties apply there; no branch-dependent key evaluation exists. This fits closed independent-record uniqueness. | One host/job record valid; duplicate whole records invalid; unknown item property invalid. Different password or optional-field presence must remain distinct. |
| `Github_medium/o39137` (JSONSchemaBench-test; case 1545) | E | Referenced fileReplacement has two closed object branches requiring src/replaceWith versus replace/with. Each branch forbids the other signature. | Both valid signatures must remain; mixed/all-four-key objects must fail. Do not dismiss the definition as unused: fileReplacements references it. |
| `eval-314` (mdonigian; case 1584) | E | A finite required race_category controller selects required luminosity versus wind, with the other field forbidden via not:{}. One local branch decision, no controller rewrite. | night requires luminosity_trace and forbids wind_profile; other categories reverse this. Test both present and both absent as invalid. |
| `eval-395` (mdonigian; case 1650) | F | The flagged oneOf is inside legacy dependencies.sample_collected. That keyword is not a Draft2020-12 assertion in the effective policy. | Do not require sample_tag merely because sample_collected is true. The original draft-era intention is not the reinterpreted schema semantics. |
| `Github_medium/o71820` (JSONSchemaBench-test; case 1709) | E | healthMonitorType branch 1 closes its object to name; branch 2 requires name and type. Thus type presence makes branch 1 impossible, even though both branches share name. | name-only and name+type records valid; interval without type invalid. Prove exclusivity using closure, not different required sets alone. |
| `eval-309` (mdonigian; case 1715) | E | Inner specimen conditional reads required enum edibility_class and adds toxin_tests/minItems. The outer anyOf chooses photographic_record or collection_label at a different instance scope and does not inspect specimen internals. | Poisonous specimen without a nonempty toxin_tests fails. Both outer alternatives remain; changing inner toxin data must not affect outer branch eligibility. |
| `eval-247` (mdonigian; case 1727) | E | Required finite breeding_status controls narrowing nullable nest_box_id to a patterned string. No target writes another controller. | active+null invalid; dormant+null valid; active+matching string valid. Verify base pattern remains applied in all string cases. |
| `eval-242` (mdonigian; case 1742) | F | The flagged conditional has no else and then is `properties:{collection_sites:{}}`. Its consequence is true for every instance, so the entire conditional is a tautology regardless of the complex guard. | Independent probes of the original conditional pass both guard sides and nonobjects. Ignore comments describing stronger intentions; only the actual schema constrains generation. |
| `38` (SchemaBench-Escape-local; case 1760) | F | Root unevaluatedProperties:false has a static set of properties and no root branch-dependent applicator. Nested arrays with uniqueness do not change which root keys are evaluated. | Known component key remains allowed even with unconstrained value; unknown root key rejected. Do not infer branch dependence from keywords anywhere in the document. |
| `eval-240` (mdonigian; case 1765) | F | The flagged conditional has no else and then is `properties:{}`. Its consequence is true for every instance, so the entire conditional is a tautology regardless of the complex guard. | Independent probes of the original conditional pass both guard sides and nonobjects. Ignore comments describing stronger intentions; only the actual schema constrains generation. |
| `cgi-italy_insula_vector-collection-render-config.schema.json` (SchemaBench-Complex-subset; case 1782) | E | Root branches are disjoint by required mode=raster/vector. Vector closure is local; options references a deterministic object property set, so its adjacent unevaluated closure can be reduced statically. Raster branch stays open. | raster+extra valid; vector+extra invalid; vector.options.optimizeSpeed valid; vector.options.extra invalid. Preserve each branch’s distinct closure scope. |
| `xwingtmg_xwing-data2_ship.schema.json` (SchemaBench-Complex-subset; case 1811) | E | stats item branches 1/2 share tags but closed branch 1 forbids recovers, which branch 2 requires. Branch 3 has disjoint attack tag and requires arc. No general overlapping-object subtraction needed. | agility/value without recovers selects1; with recovers selects2; attack requires arc. Root lacks type: preserve nonobject alternatives allowed by object-only root keywords. |
| `Github_medium/o76576` (JSONSchemaBench-test; case 1841) | E | frontend IApp versus VS are closed referenced records. IApp requires iapp fields forbidden in VS; VS requires virtualAddress forbidden in IApp. | Test both complete signatures and mixed signatures; dereference before checking disjointness. Nested bindAddr anyOf contains format annotations, not asserted IP syntax in annotation mode. |
| `271` (SchemaBench-Escape-local; case 1851) | E | Two node conditionals read the same required finite kind enum with disjoint function/data values. They are one finite dispatcher, not interacting independent controllers. Their targets do not rewrite kind. | function requires function/args/kwargs; data requires type. Extra fields remain allowed. Add explicit regression for same-controller normalization, rather than treating arbitrary conditional allOf as supported. |
| `di-unipi-socc_toskose-packager_config_schema.json` (SchemaBench-Complex-subset; case 1888) | F | uniqueItems appears on nodes, whose type is object. Array uniqueness is inapplicable there. | Do not enforce uniqueness of object values or names from this keyword; ordinary JSON key semantics are separate. |
| `Snowplow/sp_353_Normalized` (JSONSchemaBench-test; case 1962) | E | Closed postgresql branch requires postgresql and forbids mysql. Open mysql branch requires mysql. They cannot overlap because any B instance has a key forbidden by A. | Open B must retain arbitrary extras, e.g. valid mysql record plus postgresql:0 is valid. A generator that globally types/closes both branches would lose valid alternatives. |
| `Snowplow/sp_310_Normalized` (JSONSchemaBench-test; case 1984) | E | Outer value oneOf separates string and object signatures value/regex/size; closed signatures cannot overlap. The size branch also permits {} because size is optional. Its nested eq/lt/gt oneOf applies at a different child instance. | Keep {} in size-object branch. Reject two outer signatures and two size comparison keys. Do not mistake nested child choice for same-instance applicator composition. |
| `Github_hard/o76582` (JSONSchemaBench-test; case 2020) | E | Frontend partitions as o76576; iapp columns split by required IPAddress/Port kind tags or closed value signature. sslProfile oneOf is also disjoint: A requires f5ProfileNames, forbidden by closed B. | sslProfile {} is valid under B (singular name optional); A allows f5ProfileNames plus arbitrary extras. Test both to catch accidental alternative loss. |
| `527` (SchemaBench-Escape-local; case 2030) | E | Outer row type direct-complex chooses a text array versus primitive; inner text-item type is a separate controller. Its exists versus match/match-all conditionals are a finite shared-controller dispatch. | Exercise nested scopes: outer direct-complex, inner exists requires value; match requires ifdata/matches. Do not merge same-spelled type properties across instance scopes. |
| `Github_hard/o76577` (JSONSchemaBench-test; case 2039) | E | Frontend partitions as o76576; iapp column IPAddress/Port branches have disjoint required kind tags; value branch is closed and forbids kind while requiring value. | Test all three column alternatives including value without kind and rejection of mixed value+kind. Outer frontend/inner column choices affect different instances. |
| `open-contracting-extensions_ocds_submissionTerms_extension_release-schema.json` (SchemaBench-Complex-subset; case 2042) | F | Again only `definitions` at root. Missing Period/Address are reachable from unused definitions, not from root evaluation. | Root values of every JSON type validate. A merged OCDS release schema is a different input and must resolve those definitions. |
| `JsonSchemaStore/shopware-project-schema` (JSONSchemaBench-test; case 2084) | E | Each EntitySyncFilter conditional reads already-required enum type; then repeats that requirement and adds queries. Requiring an already-required controller is not a rewrite. Inner filter has no allowed queries key, making only inner type=multi infeasible. | Outer multi+field+queries:[] valid; inner multi+field+queries:[] invalid due closure. Keep outer multi while removing only the inner impossible tag. Other type alternatives remain. |
| `jeyabbalas_epiSchemas_BodyType.schema.json` (SchemaBench-Complex-subset; case 2103) | F | BMI/weight/height properties have sibling type:string. Their numeric oneOf branch is inconsistent with that type; the only possible branch is enum .F/.M/.R. | Numeric16 and string"16" fail bmi_20; ".F" passes. Do not remove sibling type to honor the apparent data-dictionary intention. |
| `664` (SchemaBench-Escape-local; case 2123) | E | Clock digital/analog/binary conditionals share one required finite type enum with mutually exclusive values. Background/message controllers are separate nested objects. Targets do not alter controllers. | Digital requires dateFormat/timeFormat; analog requires style; binary requires dateFormat/style. Keep the three finite cases and open extras; no joint-controller search is needed. |
| `Github_hard/o29813` (JSONSchemaBench-test; case 2146) | E | fileReplacement partitions by closed key signatures. Remaining oneOf sites partition boolean versus object/array/string and therefore have disjoint types. | Test both fileReplacement forms plus localize boolean/array and optimization/sourceMap object/boolean. Do not flag independent sites as interacting composition. |
| `52` (SchemaBench-Escape-local; case 2158) | F | falsepositives is string-or-array; uniqueItems has an effect only in the array branch, whose items are strings. Other oneOf sites are distinct finite const enums. No unrestricted unique object domain exists. | "ab" and ["ab","cd"] valid; ["ab","ab"] invalid. Normalize sibling uniqueItems into the array branch instead of flagging missing sibling items as arbitrary-domain uniqueness. |
| `274` (SchemaBench-Escape-local; case 2164) | E | Overlay document branch is closed and requires location; fallback branch requires fallbackCodeSamplesLanguage, forbidden by the document branch. B remains open; no overlap despite same primitive type. | {"location":"x"} valid; {"fallbackCodeSamplesLanguage":"python","location":0} also valid through open B. Preserve arbitrary extra values in B. |
| `464` (SchemaBench-Escape-local; case 2168) | F | Every flagged unevaluatedItems:false accompanies an ordinary items schema that evaluates every array position. It adds no further positional constraint; choices inside each item do not change array-position coverage. | Remove only redundant unevaluatedItems for comparison. models item oneOf is a separate exact-one presence rule over refSql/baseObject/tableReference; preserve that rule. |
| `domstolene_esas-kontrakt_domsavgjoerelse.schema.json` (SchemaBench-Complex-subset; case 2270) | E | lovbud and personForetak have closed, mutually forbidden required-key signatures. varighet uses exact-one presence of lengde or ubestemtTid over a closed object; both branches matching is rejected locally. | Retain either duration representation and reject both/none. Preserve semantic differences between ubestemtTid:false and absent. Test local referenced records, not only the large root minimal witness. |

## Concrete independent checks performed

47 instance checks were executed with `jsonschema.Draft202012Validator`, using
the original full schemas or exact selected subschemas with their original
reference definitions bundled. They checked both valid and invalid witnesses:

- Six JSON types at each definitions-only OCDS root (12 checks); the missing
  references are not evaluated. This is an extension-packaging distinction,
  not newly implemented remote-reference support.
- Four witnesses for each vacuous conditional in eval-240/242/246 (12 checks).
- o10026 first-branch witness versus impossible keys branch (2 checks).
- 786 string uniqueness (1), 52 scalar/unique/duplicate alternatives (3),
  metrics closed-record/duplicate/extra-key alternatives (3).
- CGI raster openness and vector/options closure (4).
- BodyType numeric/string-code intersection (3).
- Speakeasy overlay openness (2), Snowplow mysql extra-field preservation (1),
  F5 empty/open sslProfile alternatives (2), outer-versus-inner Shopware multi
  filter feasibility (2).

These are independent **schema semantics** checks, not execution tests of the
compiled artifact. In particular, proving two branches disjoint does not prove
that the implementation retained every valid value in either branch.

## Highest-priority execution regressions

1. **Open/closed oneOf asymmetry:** Speakeasy274 and Snowplow353 must retain open
   branch values that violate the other branch's property types. Merely accepting
   normal-looking records misses this potential incompleteness.
2. **Optional signatures:** F5 o76582 must retain empty sslProfile `{}`; Snowplow310
   must retain the optional-size `{}` alternative. Requiring a tag that the schema
   did not require silently narrows the language.
3. **Guard absence and matching:** eval-301 needs absence/true/false controller
   tests, and missing chlorophyll must match its properties-only contains rule.
4. **Conditional normalization:** 271/527/664 are finite same-controller
   dispatches. State that narrow construction explicitly in implementation tests;
   do not infer permission for arbitrary conditional chains. Shopware's inner
   multi branch is impossible while outer multi remains possible.
5. **Nonobject roots:** the X-Wing root has no type assertion; object-specific
   constraints do not exclude primitives/arrays. Verify the compiler preserves
   those alternatives under its declared generation domain.
6. **Equality and static closure:** metrics record uniqueness must distinguish
   optional absence from null and different entire records, while rejecting
   reordering-only duplicates. CGI closure must remain branch-local.

## Coverage accounting

Keep the original screen and audit rows immutable. Add reviewed classifications
as a separate layer. Do not reclassify the full corpus by assuming every accepted
schema is supported or every rejected candidate is unsatisfiable. Definitions-only
extension roots and vacuous assertions should not be advertised as coverage of
their apparent domain features. E rows remain pending execution regressions;
this document establishes why acceptance may be justified, not runtime soundness.

## Executable follow-up against the current implementation

Added `implementation/tests/test_corpus_acceptance_regressions.py`. This follow-up
runs the production OCaml compiler in `schema` mode, completion certification,
and the interactive C++ runtime. It steers named fixtures through actual runtime
decisions and compares the resulting document with the fixture. The independent
validator labels valid/invalid fixtures; it is not used as runtime enforcement.

All **21 E IDs** now have at least one executable regression of the flagged
construction. Tests retain each selected subschema's siblings and original local
reference definitions. They cover the full roots of eval-247/301/314 and the CGI
render schema; other cases use the exact relevant upstream subschema. These are
not full-root end-to-end coverage claims for every source record. They do not
exhaustively prove all value alternatives or all interactions elsewhere in each
schema. Negative fixture reachability is not a substitute for randomized
soundness tests of every runtime branch.

### Pre-fix result

11 unittest methods ran in 28.399 seconds: **10 passed, one failed**. Binary
identities at this run:

- Compiler SHA256 `ef0c45fdf2cab27f374964f746c95b18bb65506a3c6f57d82ffebffa1cf69e8e`.
- Runtime SHA256 `0e7df6cd1156ddf351ab6677620a6bc42231955281d3086ab2189b28590cbad0`.

The successful tests include open mysql/overlay alternatives with extra fields
that violate the other branch's type, empty sslProfile/size alternatives,
missing conditional controller and missing contains-predicate field, frontend
and closed-key partitions, same-controller dispatch execution, static closure,
and outer-versus-inner Shopware `multi` feasibility.

**Confirmed compiler-to-model menu metadata defect: SchemaBench664 clock.**
The three lowered plans force `type` to analog, binary, or digital. Their
`option.schema_json` predicates omit the corresponding forced tag. Consequently:

```json
{"type":"binary","position":"top-left","dateFormat":"x","style":"dark"}
```

matches both analog and binary option predicates, although the analog plan emits
`"type":"analog"`. The preexisting fixture selector chooses the first matching
predicate and receives a different, still schema-valid document. This is a
**semantic choice/menu-contract defect**, not a demonstrated schema-invalid
output or lost binary alternative. A separate scripted regression selects the
actual binary plan and successfully produces the binary witness.

`test_clock_menu_metadata_matches_forced_controller` intentionally exposes this
failure. The proper fix belongs in compiler option metadata, not in the source
schema or an oracle-based repair of generated output. The independent branch
predicate should communicate the controller specialization actually enforced by
that branch. Keep the explicit-plan reachability check as a separate assertion.
This finding supersedes “no confirmed gap” only for the model-menu contract;
the initial structural semantic review remains valid.

Reproduce:

```sh
.venv-structured-gen/bin/python -m unittest \
  implementation.tests.test_corpus_acceptance_regressions -v
```

## Corrected menu contract

Commit `a46a147a` binds each conditional option's advertised schema to the same
present/absent controller value enforced by its executable plan. The complete
11-method compiler/certification/runtime regression suite now passes, including
the previously failing binary-clock menu check. These are separating witness
regressions across all21 E identities, not exhaustive proofs of arbitrary values.
The original audit records and GPU cohort were not modified.
