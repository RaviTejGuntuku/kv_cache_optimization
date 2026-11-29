# Schema35: a live-prefix repetition loop

**The XGrammar and llguidance smoke failures are legitimate incomplete generations on an indefinitely extendable valid prefix.** This path does not show a regex translation error or an oracle inconsistency. The matcher still permits a short valid exit; the model keeps extending the wrong component until its 4096-token final budget expires.

## What the original pattern requires

The criterion has this structure:

```text
iglu:<component1>/<component2>/<component 3>/<version1>-<version2>-<version3>
```

Component 2 and component 3 match `[a-zA-Z0-9-_]+`: letters, digits, literal hyphen and underscore, with no length limit. There must be **three slashes after iglu:** before the version begins.

The model's recorded reasoning explicitly planned `iglu:com.example/user/1-0-0`, calling it valid. That has only two slashes. Both masked outputs reach exactly that text, then continue:

```text
iglu:com.example/user/1-0-0-1-0-0-1-0-0-...
     component1  /c2 /component 3, still continuing
```

The apparent versions are all part of component 3. Every repeated digit/hyphen remains legal there. A closing quote would finish an invalid criterion because the final slash and version are still missing.

## Exact native mask reconstruction on the Mac

The raw records contain no saved decision-mask entries (`decisions=[]`). The following evidence is therefore **CPU reconstruction**, using the saved normalized schema, pinned Qwen tokenizer and exact final output token IDs; it is not a claim about saved logits.

| State after final token | Criterion state | Quote token 1 | Slash token 14 | Hyphen 12 / digits 15,16 | Allowed tokens |
|---|---|---|---|---|---|
| 92 | `iglu:com.example/user/1-0-0` | Blocked | Allowed | Allowed | 34,593 |
| 98 | First extra `-1-0-0` appended | Blocked | Allowed | Allowed | 34,593 |
| 4096 | Budget exhausted, still two slashes | Blocked | Allowed | Allowed | 34,593 |

Both native engines replayed all 4096 saved tokens without rejection. At all six inspected states, their entire 151,936-entry Boolean allowed-token masks were identical, SHA-256 `a8926a664120a0ee5255871fe3ea0f5dc2c72158a9e9be24e379ab636abd8d8a`. The letter `a` was also allowed, consistent with continuing the identifier. No compiler warnings were reported.

## This is not a dead end

At both the short token 92 prefix and the final token 4096 prefix, the diagnostic continuation `/1-0-0` completes the criterion. The original independent validator accepts that value, including after the 4031-character repeated criterion prefix.

CPU probes also appended that continuation plus the remaining required JSON fields and EOS. **Both XGrammar and llguidance accepted the complete document and EOS, and the original schema validator accepted the resulting document.** These were counterfactual recognition probes only; no recorded output was repaired and no generation was retried.

The raw XGrammar and llguidance outputs are byte-identical. Their reasoning hashes are also identical (`16ebe7542e20074911da4c0da9982e5449408e2fd56f3c296875266abf50c578`). Both attempts end with `status=incomplete`, `stop_reason=final_token_budget`, and 4096 final generated tokens. That classification is appropriate.

## Interpretation and limits

The masks enforce viable continuations, not eventual termination or a preference for a shorter valid document. They block the model's premature closing quote, while permitting both the valid slash exit and arbitrarily many more identifier characters. The actual sampled path repeatedly chooses the latter. The mask does **not** force the `1-0-0` repetition; that choice belongs to generation. No raw logits were saved, so this audit cannot quantify the relative model probability of slash versus repetition.

This is a concrete distinction between “every generated token belongs to some valid continuation” and “the request returns a valid completed document within its budget.” It is not evidence of whole-library regex equivalence beyond the tested path.

## Reproducibility

Detailed hashes, versions, exact pattern, token permissions, continuation results and raw paths are in [native_prefix_trap_audit.json](native_prefix_trap_audit.json). Raw attempts:

- [XGrammar](../raw/212a116184de12e7be803ead/final.json)
- [llguidance](../raw/d7161e8a26c164e191eeb4b4/final.json)

Native replay used XGrammar 0.2.8 (`strict_mode=False`, `any_order=False`) and llguidance 1.9.1 (`lenient=False`, `coerce_one_of=False`), the saved normalized input schemas, tokenizer revision `b968826d9c46dd6066d109eabc6255188de91218`, vocabulary 151,936, and publisher EOS aliases 151643/151645. The original oracle is jsonschema 4.25.1 without FormatChecker. The audit loaded no language model and used no GPU. Raw files, frozen runtime and representation inputs were not changed.
