# Mask audit and fix log

## Scope — December 8, 2026

The v3 revision adds a mask for exact string-valued category answers. It does not
replace the existing scalar/record masks or remove their canonical serialization
restrictions. The two implementation errors below were found while developing
the new category path, not demonstrated causes of historical semantic failures.
Commits: d82fa754f (initial implementation), 0dd586841 (corrected mask integration).

| Issue | Change | Evidence / status |
|---|---|---|
| Categories previously required an integer index rather than the semantic string | Add an exact JSON-string answer language for injective string menus; map its answer back to the original branch index | Native integration tests cover enum selection, shared prefixes, Unicode, and conditional branch identity. Semantic benefit awaits the v3 GPU results. This is an interface change, not a proven repair of M296. |
| Initial literal implementation used a finite domain that could not exclude other fields' values (`Word exclusions require a table DFA`) | Compile the literal inventory into a byte-trie DFA during linking; use the existing prepared word-exclusion mechanism for each active menu | Cross-field test allows a field's own values and blocks another field's values, even though both are in the linked inventory. |
| Initial category token allowance used the active menu's longest answer, but the mask retained the global inventory's larger byte bound (`AOT_EXCLUSION_TOKEN_BUDGET_TOO_SMALL`) | Set the active byte bound to the longest active JSON wire in UTF-8 bytes; reserve that many tokens plus EOS | Multiple menus of different lengths complete in native integration tests. Existing linking requires byte-complete vocabulary; this is a conservative allowance, not a model-dependent token prediction. |

Literal alternatives are not pruned: the active menu is unchanged, and labels must
be unique, available in the prelinked inventory, and map to exactly one native
choice. Otherwise the interface falls back to indices. The source/answer key is
not used to construct labels. No retries or output repair are added.

## Historical failures: what remains unchanged

| Finding | Current status |
|---|---|
| T09: canonical object ordering prevents returning to skipped optional fields after later keys are emitted | Unfixed. Sorting the prompt did not solve it. Runtime construction from scalar holes is proposed, but must preserve uniqueness and feasible completion. No claim that v3 removes this restriction. |
| M219: closing a three-character string is blocked by `minLength: 10`, followed by repeated literal `</think>` text | Minimum length remains enforced. V3 changes the prompt to request source-supported surrounding wording. It does not change this string mask or establish that repetition is fixed. |
| Calendar/M176: model prefers an object wrapper although the hole accepts a scalar | V2 improved answer-format instructions with unchanged masks. Observed semantic improvement is a prompt fix, not a relaxation of the scalar language. |
| M296: wrong category index, with no blocked argmax token | No evidence that the old mask caused this choice. V3 tests direct labels instead of indices. |
| Unicode escape spellings, whitespace, and object-key permutations rejected by canonical masks | CPU audit documented these restrictions; v3 does not remove them. Equivalent semantic values being reachable does not imply all valid JSON spellings are reachable. |

Validation: 40 targeted prompt/generation/runner tests plus 12 prepared-artifact
and exclusion tests passed before job1203529. These checks do not constitute a
proof of the whole system's completion invariant or a full legal-token audit.
Raw CPU reachability report: `experiments/results/20261207_local_mask_audit/report.json`.
GPU v3 run: `20261208T162824Z__prompt_comparison_tacc_full`, job1203529.

## Fieldwise unique records — December 8 implementation

The semantic runtime no longer requests whole canonical records from distinct-array
or distinct-matching-array plans. It emits keys, braces, separators and nested
record structure itself. Optional properties receive presence questions; included
scalar fields receive separate VALUE holes. Scalar-valued dictionaries likewise
use separate key/value requests rather than MAP_VALUE blobs.

Compiler metadata retains all possible property names. Before model execution,
the runtime prepares a constructor frontier for each feasible array length.
Each scalar token must remain inside its scalar lexical boundary AND preserve a
valid completion of the entire fixed-length unique array. This reuses existing
exact distinct-capacity and contains-count accounting. Equality remains canonical
whole-value equality; identifiers alone are not treated as unique. No retries,
post-hoc duplicate rejection, or weakening of uniqueItems is introduced.

Tests cover duplicate blocking, same-ID distinct records, nested optional fields,
contains plus uniqueness, scalar-boundary enforcement, and a completion-resistant
byte-token selector on the actual T09 schema. Existing unsupported unique records
containing arrays remain rejected. Old complex canonical artifacts without the
new metadata require recompilation rather than silently using whole-record holes.

Context admission now accounts for individual calls, using a conservative bound
derived from array byte limits and property-name inventory. This may reject more
small-context configurations; it must not retain the previous one-hole-per-record
estimate. Preflight and generation now default to the same schema-context mode.
Per-length constructor preparation and frontier masking may add CPU time/memory;
no GPU semantic or performance improvement is claimed yet. The separately running
v3 prompt study uses its frozen earlier implementation, not these changes.
