# T19 prompt-interface development ablation

Purpose: diagnose the first-batch year error and repeated declared key observed
in the complete v15 T14/T19 GPU pilot. Preserve the original failed comparison.

- Frozen Python/prompt source: `b532d6fe` in `interface-v15-snapshot`.
- Compiler/runtime binaries copied from the tested `numeric-v15-snapshot`
  (`4f1399c6` compiler source). Hashes are recorded in each raw report.
- Backend: Qwen3-8B, revision `b968826d9c46dd6066d109eabc6255188de91218`.
- Serial HTTP hole service; same loaded model for all three interfaces.
- Original T19 schema and source request; 16 significant digits, orders −12…12;
  8,192 document bytes; 2,048 total model tokens; reasoning off; no retries.
- Styles run in order: prefix, concise, compact. Results are development/tuning
  evidence, not a held-out test or a serving performance comparison.
- The reference is used only for scoring, never in the provider prompt.

Remote command (with `SCHEMA_RUNTIME` pointing at the frozen native runtime):

```sh
python -u -m implementation.gpu.compare_interfaces \
  --tasks T19 --styles prefix concise compact --max-tokens 2048 \
  --numeric-profile '{"significant_digits":16,"min_order":-12,"max_order":12}' \
  --output experiments/results/pilot_20261125_interfaces/t19-three-styles.json
```

Source-fact scoring is fixed before these runs and accepts any permutation of
exactly the three source batches. Schema validation is independent. Raw results
must be synced to the Mac before analysis. No completed-result claim is made
by this preparation record.

## Initial results

All three runs failed with `MODEL_OUTPUT_INVALID` when the model repeated a
previously declared key in the additional-fields hole. No invalid document was
returned. Prefix used 63 model tokens, concise 111, compact 43. Prefix chose
2012 and concise chose 2020 for the first batch's year, whose source value is
1998. Thus preventing repeated keys alone would not fix semantic accuracy.
Raw artifacts and logs are synced and independently revalidated in
`experiments/analysis/pilot_20261125_interfaces/t19-three-styles.json`.

Follow-up `interface-extra-v15-snapshot`, source `e2dddeb5`, corrects the reusable
extra-fields question in concise/compact and shows the current record's fields
in concise prompts. It reuses the same loaded frozen backend, compiler and
runtime; reasoning remains off and the budget remains 2,048. This is a separate
follow-up file, not a replacement for the initial results.

## Follow-up results

The corrected concise question completes T19 with schema-valid output in 115
model tokens, but the first batch's year is 2020 instead of 1998 and the third
batch's physiology is intermediate instead of recalcitrant. This fails the
semantic rubric. Compact still repeats a declared key and fails after 86 tokens.

With the corrected concise prompt and reasoning enabled, the same 2,048-token
document budget is exhausted during the first batch's sample count. The run does
not reach either previously wrong semantic field. It provides evidence about
reasoning cost, not evidence that reasoning fixes those errors. These runs use
the same loaded backend and have no retries. Raw files and independent analyses
are retained separately as `t19-extra-question.json` and
`t19-concise-reasoning.json`.

## T18 whitespace-constructor smoke

Source `b3aafd1c` compiled the previously rejected `\s` patterns. The existing
frozen native backend accepts the resulting 256-column UTF-8 automata. The
unchanged original T18 request completed with schema-valid output in **101 model
tokens** using concise prompts, reasoning off and no retries. The task permits
invented realistic records; biological realism is not scored and its reference
is not a unique answer. Raw output: `t18-whitespace.json`.

First-use mask preparation totalled about 17.93 seconds, including 7.18 seconds
for `origin_varietal` and 9.26 seconds for `dominant_species`. This is measured
adapter preparation, not a serving-throughput result. The next optimization
computes exact maximum wire lengths AOT for finite regex languages, so token
completion tables do not allocate the entire document allowance for each hole.

## Bounded mask allocation and grouped records

`t18-bounded-mask.json` uses compiler/runtime `fd349667`. Exact finite-language
wire maxima reduced observed first-use mask preparation from 17.9344 to 9.9731
seconds, with identical prompts, output and 101 model tokens. The derived
`finite-mask-allocation.json` records hashes and per-hole observations. This is
a single shared-backend preparation comparison, not a throughput result.

`t19-grouped-records.json` uses experimental client `01511a25`, the bounded-mask
compiler/runtime, and the same frozen shared backend. It passes schema and
all-source-fact checks in 148 model tokens without reasoning or retries. The
mask enforces object syntax; proposal validation and native replay enforce the
remaining checks. It is off by default, not the production exact group kernel.
The scalar failures remain preserved. Whole-document baselines also passed T19.
