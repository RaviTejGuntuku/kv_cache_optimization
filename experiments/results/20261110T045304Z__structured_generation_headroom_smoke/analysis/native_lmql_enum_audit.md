# Native LMQL empty-branch audit

The empty property name in task 35 is explained by a **pinned upstream REGEX prefix-consumer defect**, independently reproduced on the CPU. It is not necessary to invoke the resident bridge, EOS aliases or chunk streaming to explain this event. This audit does not certify unrelated transport paths.

The saved handwritten input has `REGEX(BRANCH, PATTERNS['BRANCH'])`, with the exact pattern `"(pojo|json)"`. Its intended language contains precisely `"pojo"` and `"json"`; it does **not** contain `""`. No enum assertion was relaxed by the handwritten translation.

Evidence is in [native_lmql_enum_audit.json](native_lmql_enum_audit.json). The [CPU reproduction](repro_native_lmql_enum.py) reads the original raw record and constructs the upstream vocabulary mask with the pinned Qwen tokenizer. It neither loads model weights nor changes frozen/runtime inputs.

## Recorded event and deterministic reproduction

Raw record: `raw/17a840eecd6881fbe07b3d91/final.json`, system LMQL, task 35.

| Observation | Result |
|---|---|
| Call index 6, counting reasoning as index 0 | Input ends at `"pii":[{`; first proposed token is 3014 |
| Pinned HF tokenizer decoding of token 3014 | `""` |
| Upstream LMQL vocabulary spelling for 3014 | `""` |
| Upstream initial prefix mask for `"(pojo|json)"` | Allows token 3014 |
| `Regex(pattern).is_prefix('""')` | `True` |
| `Regex(pattern).d('""').pattern` | Empty string |
| Native fullmatch and Python `re.fullmatch` | Both reject `""` |
| Next raw call, index 7 | Input already contains `"pii":[{"":{"field":` |

The first bad token is therefore admitted by the native mask. After it is accepted, the derivative incorrectly looks complete. The handwritten program tests `BRANCH == '"pojo"'`; the unexpected `""` value takes its `else` JSON branch, explaining the following `field`, `jsonPath` and `schemaCriterion` scaffold. Repeated proposals within the 16-token speculative chunk are not needed to produce the bad committed branch: its first token already contains both quotes.

## Exact upstream causal path

Upstream commit: `fc8edd4457dc5a5e4e595302166bec797582bf53`.

1. In [`regex.py` lines 140–151](https://github.com/eth-sri/lmql/blob/fc8edd4457dc5a5e4e595302166bec797582bf53/src/lmql/ops/regex.py#L140-L151), `_consume_char` processes a `SUBPATTERN`. When the required `(pojo|json)` group fails to consume the next closing quote, `dsseq` is `None` and `is_consumed` is false. Lines 147–149 retry the remaining sequence **before** lines 150–151 reject `dsseq is None`. The remaining sequence is the final quote, which matches. This skips a mandatory group as though it could be empty.
2. [`token_set.py` lines 155–166](https://github.com/eth-sri/lmql/blob/fc8edd4457dc5a5e4e595302166bec797582bf53/src/lmql/ops/token_set.py#L155-L166) builds a prefix mask by applying `Regex.is_prefix` to each native vocabulary token. The incorrect true result enables token 3014.
3. [`ops.py` lines 758–770](https://github.com/eth-sri/lmql/blob/fc8edd4457dc5a5e4e595302166bec797582bf53/src/lmql/ops/ops.py#L758-L770) takes the derivative. Lines 763–765 treat an empty derivative as a completed match and require EOS, even though a strict fullmatch rejects the value.

This is **not specifically a shared-prefix or nullable-alternative issue**: the two words start with different letters, and the mandatory singleton-group pattern `"(pojo)"` also wrongly admits `""` as a prefix. The group-free control `"pojo"` rejects it. A naive rewrite to a whole quoted alternation also loses a valid `json` derivative continuation in this pin, so no replacement is recommended without another full audit. No upstream algorithm or frozen manual source was edited.

## Separate criterion repetition

The long `schemaCriterion` repetition is a different phenomenon. The raw fragment has only two slashes:

`"iglu:com.example/user/1-0-0-1-0-0-...`

The saved regex requires three slash-separated components **before** the version. Digits and hyphens are legal inside its unbounded third component. Appending `/1-0-0"` to the recorded criterion fragment yields a strict Python-regex fullmatch. Thus this is a legal **criterion-local** prefix which the model can keep extending; it is not evidence of mask overacceptance at that position. It does not repair the earlier invalid branch in the document.

Calls 19–257 contain 3,820 actual proposed tokens, and every next input ID sequence in this tail equals the previous input plus its entire previous proposal. That is real continued generation rather than a repeated discard/retry tail. The budget audit is separate from the empty-branch defect.

## Interpretation

The recorded primary result remains `incomplete` because the aggregate token budget was exhausted. Add a secondary observation: **native constraint violation — committed BRANCH is outside its declared two-value enum**. A truncated document should not be assigned a final schema-error verdict solely from parsing its partial text; the local branch violation is nevertheless already demonstrated.

Compiler acceptance and positive singleton fixtures do not establish faithful runtime enforcement of this enum. The support/conformance report must disclose the native prefix overacceptance, while preserving the distinction between the correct handwritten constraint language and the upstream operation's larger accepted prefix language. This is neither an authoring omission nor permission to loosen another arm or repair this output.

Reproduce from the repository root:

```sh
PYTHONPATH=/tmp/structured-headroom-lmql/src:$PWD .venv-structured-gen/bin/python experiments/results/20261110T045304Z__structured_generation_headroom_smoke/analysis/repro_native_lmql_enum.py
```
