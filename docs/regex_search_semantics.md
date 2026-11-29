# JSON Schema pattern search

`pattern` searches the instance string; it does not implicitly anchor it.
[Draft 2020-12 Core §6.4](https://json-schema.org/draft/2020-12/json-schema-core#section-6.4)
explicitly requires this distinction.

| Schema fragment | Accepted | Rejected |
|---|---|---|
| `{"pattern":"cat"}` | `cat`, `a cat`, `cat\n` | `dog` |
| `{"pattern":"^cat"}` | `cat`, `cats` | `a cat` |
| `{"pattern":"cat$"}` | `cat`, `a cat` | `cats`, `cat\n` |
| `{"pattern":"ab\|cd"}` | `XcdY`, `ab` | `ac` |
| `{"pattern":"cat","maxLength":5}` | `a cat` | `xxcatx` |

These examples assume string instances. Non-string applicability is unchanged.
The empty pattern, start-only anchor, and end-only anchor match every string.
Escaped dollar signs are literals, not anchors.

The parser distinguishes optional outer anchors from escaped literals. It inserts
an arbitrary-Unicode-scalar prefix/suffix when the corresponding anchor is absent,
then uses the existing AOT character/byte DFA pipeline. These surrounding languages
include line terminators; substituting regex dot would incorrectly exclude them.
Length assertions still apply to the whole instance, not only the matched substring.
The runtime receives the same DFA plan and performs ordinary mask transitions.

Internal assertions and anchor-sensitive top-level alternatives such as `^a|b$`
still report `CONSTRUCTION_UNAVAILABLE`; they are not silently reinterpreted as
`^(a|b)$`. Unanchored `a|b` and explicitly grouped `^(a|b)$` are supported.
Backreferences, lookaround and unsupported Unicode-property syntax remain outside
the current implementation.

Tests compare supported patterns with Node's ECMAScript Unicode oracle, including
newlines, non-BMP characters, one-sided anchors, empty expressions, literal dollar
signs, alternation, and whole-string length limits. Native execution verifies
valid and invalid responses. This is CPU correctness evidence, not a new GPU result.
