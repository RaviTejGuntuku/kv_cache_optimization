# Regular whitespace classes

The compiler now accepts `\s` in the existing anchored positive regex fragment,
including inside character classes such as `^[A-Za-z\s]{3,50}$` (original T18).
It uses the 25 ECMAScript WhiteSpace/LineTerminator code points, including Unicode
space separators and U+FEFF. It excludes U+0085 and U+180E. See the
[ECMAScript character-class definition](https://tc39.es/ecma262/2026/multipage/text-processing.html#sec-characterclassescape)
and [lexical whitespace definitions](https://tc39.es/ecma262/2026/multipage/ecmascript-language-lexical-grammar.html#sec-white-space).

Compilation first determinizes over the decoded character alphabet and applies
character-length constraints. It then expands each character into its canonical
JSON UTF-8 wire spelling and determinizes the byte language. Thus a three-byte
Unicode space counts as one JSON character while consuming three wire bytes.
The native runtime already supports 256-column byte tables; execution remains
table lookup, with no runtime regex engine or Unicode-property queries.

This historical whitespace checkpoint did not support complements, wildcard, or
unanchored expressions. Subsequent [Unicode class support](unicode_regex_generation.md)
and [pattern-search support](regex_search_semantics.md) cover those forms. General
Unicode properties and lookaround remain unsupported; `\s` is not restricted to ASCII.

Tests compare the whitespace set with Node's ECMAScript Unicode regex oracle,
exercise decoded lengths, canonical wire encodings and token/byte completion
budgets, and replay original T18 through the native generator. The independent
Python `pattern` validator now delegates to Node because Python's native `\s`
and `\d` differ from ECMAScript. This oracle is outside generation; it does not
choose or repair outputs. Other validation keywords retain jsonschema's
implementations. Oracle process errors/timeouts abort verification rather than
being treated as valid or invalid instances. Node is therefore a dependency of
the diagnostic validator as well as the regex tests.

## Finite-language mask allocation

For a finite regex language, an AOT graph pass computes the exact longest accepted
JSON wire. It ignores dead states, reports unboundedness when a reachable live
cycle exists, and otherwise computes longest suffix lengths on the DAG. The
runtime caps each hole's allowance by this derived maximum and passes it as the
native mask's allocation bound. This does not impose a new policy cutoff or
remove any value. For T18 the two whitespace patterns have maxima of 302 and
362 bytes, including JSON escapes and quotes, rather than the 8,192-byte document
allowance. The full 166-test regression suite passes after this optimization.

Finite byte DFAs also merge equivalent residual languages AOT by bottom-up
hash-consing of the live DAG. Dead cycles do not make a finite language cyclic.
Unbounded live languages retain their existing automata. Product-automaton
equivalence checks against the preceding T18 artifacts found identical languages
for all six patterns; whitespace DFAs shrink 803→753 and 963→903 states, while
the surface-treatment alternatives shrink 25→19. This introduces no runtime
search or restriction on semantic alternatives.
