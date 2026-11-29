# Regex character sets and Unicode literals

The OCaml regex parser now supports `\D`, `\W`, and `\S`, both as atoms and inside character classes. A typed finite/cofinite set representation computes class unions and negations ahead of DFA construction. It does not enumerate all Unicode characters to represent a complement.

| Pattern | Meaning | Accept / reject examples |
|---|---|---|
| `^\D+$` | One or more non-ASCII-digit characters | Accept `é`, `abc`; reject `a1` |
| `^[0\D]$` | One non-digit, or the digit zero | Accept `0`, `é`; reject `1` |
| `^[^\D\W]$` | Complement of non-digit union non-word | Accept `3`; reject `a`, `é` |
| `^\S$` | One character outside ECMAScript whitespace | Accept `é`; reject a nonbreaking space |
| `^[é-ê]$` | Literal Unicode range | Accept `é`, `ê`; reject `e` |
| `^😀é?$` | Unicode literals with ordinary quantifiers | Accept `😀`, `😀é`; reject `😀éé` |

`` (backspace) is recognized by `\b` **inside a character class**. Outside a class, `\b` is a [word-boundary assertion](regex_word_boundaries.md), now compiled ahead of time along with the non-boundary assertion. `\p` / `\P` property escapes, encoded regex escapes, and backreferences also remain explicit errors. This does not change the agreed regular-language support policy.

Literal Unicode characters are decoded into scalar values before character-DFA construction. Length bounds count scalars; output budgets count canonical JSON UTF-8 bytes. Ranges crossing the surrogate interval retain only scalar values, consistent with the existing supported string domain. This is not a claim to generate lone-surrogate string values. A JSON Unicode escape that decodes into a literal character is supported; a regex escape such as the six characters `\u00e9` remains a separate, unimplemented syntax.

Set semantics follow [ECMAScript CharacterClassEscape](https://tc39.es/ecma262/multipage/text-processing.html#sec-characterclassescape) with Unicode matching and no case-insensitive flag. `\d` and `\w` remain ASCII classes; `\s` uses ECMAScript whitespace and line terminators. No new runtime instruction or artifact version is needed: generation uses the existing byte DFA and budget masks.

Tests compare accepted values with Node's `new RegExp(pattern, "u")`, including combined complements, whitespace, supplementary-plane literals, BOM, scalar endpoints, ranges crossing the surrogate interval, invalid ranges and byte-budget boundaries. Evidence is in `experiments/results/pilot_20261126_regex_sets/`. The 26 authored policy probes now compile 19 examples, leaving 7 construction gaps; these are not benchmark coverage percentages.
