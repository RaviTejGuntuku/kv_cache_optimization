# CPU candidate: task 35 branch enum

**A semantically equivalent native encoding works for this two-value branch in the tested pin:** emit the opening quote, generate an unquoted `pojo|json` word with native REGEX, then emit the closing quote. Both allowed branch names remain model choices. This is a candidate for review, not an applied change or a full 24-case fix.

All probes ran locally on the CPU. Frozen source, patterns, bridge and upstream library files were not edited. [Results and input hashes](results.json) accompany standalone reproduction scripts in this directory.

## Candidate and language preservation

The current intended variable language is exactly `{"\"pojo\"", "\"json\""}`. The candidate generates a word in `{pojo,json}` between two supplied quote characters, yielding exactly the same two JSON key spellings. No optionality, alternative or decoded data value is removed; no witness is fixed.

Conceptual native LMQL:

```text
"{QUOTE}"
"[WORD]" where REGEX(WORD, ENUM_WORD_PATTERN)
"{QUOTE}"
```

`QUOTE` is an external literal quote constant; `ENUM_WORD_PATTERN` is `pojo|json`. In the task 35 in-memory probe, the existing branch comparison receives `QUOTE + WORD + QUOTE`, so its control flow remains equivalent.

## Evidence

- Every prefix of both `pojo` and `json` retains its valid continuation under native derivatives. Empty quoted text, wrong words and concatenated alternatives are rejected as word prefixes.
- For **all seven nonterminal word prefixes**, an exhaustive scan of the pinned Qwen vocabulary found **zero extra and zero missing non-EOS tokens** against the finite two-word language. Token 3014, the bad `""` token from the smoke, is excluded. Both complete words yield the native EOS-only completion case.
- Six actual tiny-random-Qwen native REGEX queries returned valid quoted words: four `json`, two `pojo`. Six native unquoted membership queries also returned valid values from both arms. These are CPU transport/control checks, not 8B-model accuracy or timing results.
- An in-memory copy of task 35 with **only the branch encoding changed** passed six whole-output original-schema checks: four pojo entries and two json entries. Other fields were narrowed by native singleton fixture constraints; the branch word retained both choices. This verifies branch/scaffold composition, not unrestricted conformance of every remaining task 35 assertion.

The native REGEX path used one to three speculative chunks in the small word probes; membership used one. These fixture work counts should not be used as benchmark performance claims.

## Rejected alternative

Replacing the original pattern with `"(?:pojo|json)"` is **not** a faithful operational workaround in this pin. Its derivative at the empty prefix becomes `"pojo|json"`, changing precedence. Valid-arm continuation checks fail, and its initial Qwen mask additionally permits unquoted `j`, `js` and `json` tokens. It rejects the observed empty-quote token but introduces another error.

Do not apply global automatic quote removal either. For example, unquoted `user_id|user_ipaddress` has a native empty-prefix derivative `user_id|paddress`, losing a valid arm. Explicitly factoring `(user_i(d|paddress))` preserves the tested valid continuations. Other enums and patterns need their own positive/negative-prefix and vocabulary-mask audit.

## EOS and native bias behavior

The raw vocabulary matcher sets an EOS bit at partial regex prefixes, but that raw bit alone is not the effective interpreter permission. Observed initial LMTP biases give allowed word tokens `+100`, while both publisher EOS aliases and token 3014 receive `0`.

With a CPU model hook increasing EOS logits by **5**, REGEX and membership both still return valid words. An artificial **+10,000** EOS hook overrides the upstream finite bias and produces empty words in both forms. That extreme test demonstrates the general finite-bias nature of this native backend; it is not a quote-specific counterexample or a proposed measurement setting. No hard-mask guarantee or exhaustive model-level proof is claimed.

## Reproduce

From the repository root, use the pinned local checkout and CPU environment:

```sh
PYTHONPATH=/tmp/structured-headroom-lmql/src:$PWD .venv-structured-gen/bin/python experiments/results/20261110T050252Z__structured_generation_headroom_pilot/analysis/lmql_enum_workaround_cpu/probe_enum_derivatives.py
PYTHONPATH=/tmp/structured-headroom-lmql/src:$PWD .venv-structured-gen/bin/python experiments/results/20261110T050252Z__structured_generation_headroom_pilot/analysis/lmql_enum_workaround_cpu/probe_native_qwen_masks.py
PYTHONPATH=/tmp/structured-headroom-lmql/src:$PWD .venv-structured-gen/bin/python experiments/results/20261110T050252Z__structured_generation_headroom_pilot/analysis/lmql_enum_workaround_cpu/probe_tiny_qwen_words.py
PYTHONPATH=/tmp/structured-headroom-lmql/src:$PWD .venv-structured-gen/bin/python experiments/results/20261110T050252Z__structured_generation_headroom_pilot/analysis/lmql_enum_workaround_cpu/probe_task35_in_memory.py
```

The EOS model-control probes are also saved separately. None launches a GPU or writes a candidate into the frozen manual pack. Applying a new representation, auditing the remaining assertions and authorizing a new cohort are separate next steps.
