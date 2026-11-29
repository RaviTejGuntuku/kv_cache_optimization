# Early continuous-stream semantic failure audit

Evidence: immutable `20261129_original60_json_stream/evaluations/M-eval-140.json` and `M-eval-434.json`; Qwen3-8B, reasoning off, seed 0, temperature 0.6. This is diagnosis, not a replacement measurement.

| Case | Recorded event | Interpretation |
|---|---|---|
| M-eval-434 | At output byte 66, after `escapement_count":`, the unmasked argmax was space followed by quote. The mask blocked it, removed 0.65155 probability mass, and sampled `null`. Source requested string `"42"`. | Direct evidence that compact-only JSON formatting interfered with the preferred string opening. A bare quote remained legal; this does not prove what the complete unconstrained answer would have been. |
| M-eval-140 | Runtime forced `inspector_registry":{"inspector_id":"INSP-`. Model then sampled `1B2`; at the fourth required character, its preferred closing token was blocked (removed mass 0.999970), producing `A`. | The first wrong character was an unblocked model choice. Forced lexical segmentation is a plausible conditioning problem, not a proven causal explanation. |
| M-eval-140 | After the inspector subtree, the model selected `structural` with its unmasked argmax and removed mass about 7.52e-13; optional keel resistance 2.7 was omitted. | This omission was not direct masking pressure at the key choice. Required-first field ordering may affect attention; no counterfactual has established that explanation. |

The actual cached Qwen tokenizer encodes `INSP-` as `[687,4592,12]`, but `INSP-A1B2` as `[687,4592,6691,16,33,17]`: token 6691 is `-A`. Injecting the partial prefix `INSP-` commits the standalone hyphen token before the model can choose the normal merged token. Likewise `":` is token 788 while `":"` is token 3252. The runtime's byte language was schema sound but unnecessarily constrained JSON spelling and lexical token boundaries.

Next cohort only: force complete deterministic spans, never internal prefixes of unresolved scalar/key choices; permit standard JSON whitespace at lexical boundaries, accounting for every byte in existing execution limits. Keep the current GPU cohort frozen. Schema conformance, duplicate detection, and completion reservations must pass CPU tests before deployment. Full logits and counterfactual generations were not recorded, so this audit does not attribute all semantic failures to tokenization.

## Local fix validation

The next-cohort native change passes 28 prefix/frontier tests, including an independent Draft 2020-12 validator on adversarial byte-selector outputs. It covers spaces before quotes, commas and closing delimiters in constructor-generated JSON; shared enum prefixes; rejection of whitespace inside numeric/keyword lexemes; and uniqueness despite leading insignificant whitespace. The completion reservation still counts every emitted byte. Python adapter expectations were updated for sampled quotes; all10 adapter tests pass, including complete identifier tokens and whitespace-bearing tokens (0abf4149d).

Scope limitation: a `canonical_dfa` covering an entire unique record still uses its existing canonical internal spelling/order. This change permits whitespace before that domain, not arbitrary internal reformatting of its object language (which would require canonicalizing duplicate-detection captures). Thus this is not a claim that every supported byte language now accepts every JSON serialization. For T09, lexical canonical key order places optional retention/slopes fields before required unit fields: selecting `unit` skips those earlier optional alternatives. The later forced closing brace is not itself evidence of alternatives being deleted.

## Frozen 60-artifact regression after the fix

CPU audit completed at source `0abf4149da61a3edc04975edbc2ec73438f142bf`, runtime SHA-256 `d83e0e02b3b14647bac537fb7f0c3d7ffa8bed23b78d5dcc1e197da0dd1a11ff`.

| Unchanged saved-artifact probe | Before | After |
|---|---:|---:|
| Saved generated documents reachable | 52/52 | 52/52 |
| References reachable through legacy serializer and frontier | 51/52 | 51/52 |
| Tasks without an original prepared artifact | 8 | 8 |
| Reachability-status regressions | — | 0 |

The unchanged missing reference is B-o60293, whose old artifact's 256-byte string limit excludes the reference. Missing artifacts remain M-eval-253,272,274,283,284,287,293 and T20. M-eval-287/T20 are policy exclusions; the other six require separate current-compiler checks. No schemas, old artifacts, or global compiler settings were changed. This is reference/output steering on CPU, not evidence of improved model semantics.

Command: `PYTHONPATH=. .venv-structured-gen/bin/python experiments/analysis/native_stream60_audit.py --output experiments/results/20261129_native_stream60_cpu_lexeme_whitespace`.

Raw results remain local in that new directory; previous cohorts are intact. Combined native and Python stream integration regression: **38 tests passed** (`test_runtime_prefix` and `test_stream_generation`). Whole-record canonical DFA internal whitespace/order remains restricted as described above. Nothing was deployed to the active GPU run.
