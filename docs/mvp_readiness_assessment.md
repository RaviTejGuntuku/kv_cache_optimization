# MVP readiness assessment — 2026-11-26

Historical pre-fix assessment. See the [updated preliminary results](mvp_preliminary_results_20261126.md) for the subsequent implementation and measurements.

The core constructors are implemented, but the selected feature contract is not
complete. This assessment does not turn a feature-screen candidate into a claim
of compiler acceptance or model-generation success.

## Fresh measurements

- Unchanged headroom44: **29 archived by dialect**, **12 compiled**, **3 rejected**.
  Only the15 retained schemas were recompiled; archived cases were not rewritten.
- Of29 historical constrained-decoder failure schemas:20 are archived;6 compile
  now;3 are rejected. Historical failure labels include construction, invalid
  output and incomplete outcomes; they are not a fresh model comparison.
- Deterministic active-corpus pilot: **24/25 compiled**. Selection is the lowest
  source hashes among feature candidates, four per suite plus all five ExtractBench
  schemas. This is neither a stress-selected nor representative coverage estimate.
- The full2,179-candidate working set has **not** received a fresh compiler sweep.
  There is no defensible implementation-completion percentage for that set yet.

All fresh compilations used8,192 output bytes,16 significant numeric digits,
orders[-12,12] and128 recursive calls. No GPU/model calls occurred.

## Implementation versus remaining work

| Contract area | Current assessment |
|---|---|
| Types, finite choices, numeric bounds/`multipleOf`, regular strings | Implemented constructors, exact arithmetic and constrained value domains; combination/budget checks remain part of verification |
| Named/open keys, disjoint patterns, property names and counts | Implemented; a concrete2020-12 metadata-rejection gap remains (below) |
| Arrays/tuples, scalar and supported closed-record uniqueness, one matching predicate | Implemented constructors and focused tests; complete allowed-combination audit remains |
| Local `anyOf`/`oneOf`, deterministic intersections and presence rules | Implemented restricted constructions; redundant branch declarations can hide a supported exact-one-presence case |
| Isolated finite-controller conditionals | Implemented; two independent controllers on the same object still fail, despite being in the accepted policy |
| Static references, bounded recursion, static evaluated-location closure | Implemented core paths; external dependency packaging and remaining combination checks need verification/work |
| Formats | Annotation mode implemented. No explicit assertion profile/constructor interface is implemented; those promised adapters remain unfinished |
| Completion and serving | Byte/count/recursion limits and completion-aware masks exist; compile success is not proof of valid model completion. Updated end-to-end comparison remains necessary |

Three concrete implementation gaps were reproduced without adding any legacy
compatibility requirement:

1. **Exact-one field presence with redundant branch properties.** Headroom
   stress12's `varighet` schema requires exactly one of `lengde` or `ubestemtTid`.
   Each branch repeats the corresponding property schema already imposed by the
   parent. Removing only those redundant declarations makes the extracted fragment
   compile. Original/reduced validators agree on the saved separating examples;
   the equivalence follows because the repeated assertions are identical to the
   unconditional parent assertions. Fixing this first blocker does not establish
   that the entire source schema will then compile.
2. **Independent conditional groups.** A closed object with Boolean controllers
   `a` and `b`, and disjoint consequences requiring `x` and `y`, fails with
   `Applicator sibling intersection pending`. The single-condition version compiles.
   This is an agreed feature, not an interacting-chain exclusion.
3. **Legacy `id` used as metadata under the2020-12 default.** Candidate
   `JSONSchemaBench-test/Github_hard/o83838` fails at `/properties/networks`.
   A minimal pattern dictionary with `id` reproduces the rejection; removing that
   non-assertion metadata makes the same dictionary compile. Correct2020-12
   annotation handling does not require legacy ID resolution. Later blockers in
   the whole schema remain untested.

These findings are not an exhaustive bug count. Finish these contract gaps, then
measure the full candidate set to discover additional first-blocker combinations.
Do not resume systematic legacy adapters or enlarge the chosen feature fragment.

## The three retained headroom rejections

| Case | Current blocker | Assessment |
|---|---|---|
| stress12 — Norwegian court decision schema | `varighet` exact-one presence obscured by repeated branch property declarations | **Implementation gap within selected scope** |
| stress31 — o40454 chart data | Open object `oneOf`: inline data vs URL vs named data source; no enforced exclusive type/tag/key partition | **Outside the current selected construction** |
| stress40 — RunConfig | Manual/file SBOM `oneOf` has optional `_type` discriminators; objects can satisfy both branches when the tag is absent | **Outside the current required-tag construction** |

For stress31, one object can contain the fields required by multiple alternatives;
the generator must exclude the other complete branch languages, not merely choose
a branch. For stress40, `default: "manual"` does not require `_type` to be present.
Making that tag mandatory would remove currently valid documents, so it is not a
sound transparent rewrite. These two rejections should not be hidden by accepting
and dropping exact-one semantics.

## Recommended implementation order

1. Fix the three reproduced in-scope constructor/metadata gaps, with positive and
   negative generation probes. Keep explicit format assertions separate from the
   default annotation-mode benchmark contract.
2. Compile the2,179 candidates and29 certificate cases with original schemas and
   explicit generation limits; separate feature exclusions, missing dependencies,
   unsatisfiability, resource limits and implementation gaps.
3. Run schema-conformance/completion comparisons on a hard retained subset before
   making performance or successful-completion claims.

Evidence: [fresh headroom dispositions](../experiments/results/20261126_mvp_readiness/headroom44.jsonl),
[headroom summary](../experiments/results/20261126_mvp_readiness/summary.json),
[25-schema compilation pilot](../experiments/results/20261126_mvp_readiness/corpus25/summary.json),
[conditional probes](../experiments/results/20261126_mvp_readiness/contract_probes.json),
[exact-one presence probe](../experiments/results/20261126_mvp_readiness/headroom12_gap_probe.json),
[annotation probe](../experiments/results/20261126_mvp_readiness/annotation_gap_probe.json).

## All44 original cases

S=benchmark-stress; C=benchmark-control. Archived means out of the active dialect partition, not a fresh compiler failure.

| Case | Title | Disposition | Reason |
|---|---|---|---|
| S10 | JSON schema for Azure IoT Edge Deployment version 2.0 | Archived | older_draft |
| S25 | Uniswap Token List | Archived | older_draft |
| S26 | Content Queue Config Schema | Compiled | Fresh compilation succeeded |
| S27 | Root iAgree schema. | Archived | older_draft |
| S28 | o89743 | Archived | older_draft |
| S29 | o76577 | Compiled | Fresh compilation succeeded |
| S30 | JSON schema for CacheManager configuration files | Archived | older_draft |
| S31 | o40454 | Rejected | Outside supported exclusive-partition construction |
| S32 | Recommended Sequence | Archived | older_draft |
| S33 | o21226 | Archived | older_draft |
| S34 | o21439 | Archived | older_draft |
| S35 | sp_352_Normalized | Compiled | Fresh compilation succeeded |
| S12 | domstolene_esas-kontrakt_domsavgjoerelse.schema.json | Rejected | In-scope presence normalization gap |
| S20 | HE HapticJsonSchema V2 | Archived | older_draft |
| S36 | Root Object | Archived | older_draft |
| S37 | Table Schema | Archived | older_draft |
| S38 | hijaaack_JB.TcHmiSimpleDoubleRangeSlider_TchmiConfig.Schema.json | Archived | older_draft |
| S39 | MIBiG Submission form | Archived | older_draft |
| S40 | RunConfig | Rejected | Outside supported exclusive-partition construction |
| S41 | Open Attestation Schema 3.0 | Archived | older_draft |
| S42 | The root schema | Archived | older_draft |
| S43 | oscem-schemas | Archived | older_draft |
| S44 | usnistgov_NetSimulyzer_schema.json | Archived | older_draft |
| S45 | varfish-org_clinvar-this_summary_response_schema.json | Archived | older_draft |
| C01 | Аргументы процедуры datasource.CreateDataSource | Archived | older_draft |
| C02 | o79592 | Archived | older_draft |
| C03 | o90442 | Compiled | Fresh compilation succeeded |
| C04 | calculate_area_7a7eb9fa | Compiled | Fresh compilation succeeded |
| C05 | o89888 | Archived | older_draft |
| C06 | calculate_area_fc59ddf9 | Compiled | Fresh compilation succeeded |
| C07 | calculate_area_fbf02501 | Compiled | Fresh compilation succeeded |
| C08 | search_news_eceea94e | Compiled | Fresh compilation succeeded |
| C09 | o69744 | Compiled | Fresh compilation succeeded |
| C10 | vsix-publish | Archived | older_draft |
| C11 | (untitled) | Archived | unversioned |
| C12 | thumbnail | Archived | older_draft |
| C13 | vrukshaliii_monokle-templates-plugins_form-schema.json | Compiled | Fresh compilation succeeded |
| C14 | giacomovolpi_SecurePOS_MessageSchema.json | Archived | older_draft |
| C15 | Parameters for Detection By Tracker Node | Archived | older_draft |
| C16 | Disease | Archived | older_draft |
| C17 | Fighter Schema | Archived | older_draft |
| C18 | lintnet-modules_k8s_main_config_schema.json | Compiled | Fresh compilation succeeded |
| C19 | unb-mds_2024-1-Squad02-CulturaTransparente_gazette_schema.json | Archived | older_draft |
| C20 | Test Card Schema | Compiled | Fresh compilation succeeded |
