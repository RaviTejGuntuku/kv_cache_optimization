# Development comparison — correctness first

This is the fixed **24-task tuning set** (21 stress tests, 3 smoke tests), not a
held-out paper evaluation. Original schemas, requests and references are unchanged.

## CPU contract probes

[Raw token-mask and value-reachability results](mask_replay.json).
Versions: XGrammar 0.2.8, llguidance 1.9.1, Transformers 4.57.1.
These pinned versions are not a claim about the newest releases.

| System/configuration | Schemas compiled / 24 | Probes exercised | Invalid probes accepted | Valid probes blocked |
|---|---:|---:|---:|---:|
| Our current compiler/generator | 5 | 16 | 0 | 0 |
| XGrammar, fixed key order | 23 | 77 | 7 | 1 |
| XGrammar, arbitrary key order | 23 | 77 | 26 | 1 |
| llguidance, strict | 12 | 42 | 0 | 2 |

The denominators differ. Our small covered slice is sound on these probes, **not an
overall coverage win**. Two additional tasks now produce their intended compile
errors; 17 still lack their intended implementation disposition.

Our column steers the real generator toward each probe through its hole interface.
Baseline columns replay actual tokenizer IDs and EOS through the compiled masks.
Fixed-order XGrammar receives schema-ordered keys; values are unchanged. A blocked
valid serialization is not proof that every serialization of that value is blocked.
`format` is annotation-only in our declared profile; baseline default handling may
be stricter. No schema rewriting is used to equalize that behavior.

Concrete separator: T06's schema has an optional `rind_microlattice` controller.
Because its `if` does not require that field, absence still triggers `then`.
`{"cave_aisle":"N","affinage_weeks":16}` is invalid without `culture_lineage`.
Our generator cannot emit it; fixed-order XGrammar accepts the corresponding probe;
strict llguidance rejects compilation of the schema.

## Live development protocol

`implementation.live_comparison` uses the same pinned Qwen3-4B weights, greedy
sampling, original task/source and document schema for every system. Our questions
are generated without consulting references. There are no retries. Separate
conditions compare native local masks, unmasked holes, XGrammar and llguidance.

The native condition temporarily uses XGrammar for syntax-only extra-object holes,
then applies our runtime's duplicate-key/collision checks. Native failure-frame
masking is incomplete. Dynamic local-mask preparation is measured, not hidden.
The serial Transformers adapter is a diagnostic harness, not a serving benchmark.

Every attempt records schema validity, explicit failure, strict extraction checks
where defined, token counts, preparation cost and wall time. Reference equality for
other tasks is diagnostic only. Expected rejections do not count as generated
correct documents. Full performance optimization follows correctness for each slice.

The first T03 pilot exposed a semantic failure despite valid JSON: long prompt
packets made the model answer the full document instead of one hole. The compact
question template now names the field and source-order item and ends with an
explicit one-value instruction. Both pilot outputs must be retained; this is prompt
tuning on the development set, not an independent accuracy result.
