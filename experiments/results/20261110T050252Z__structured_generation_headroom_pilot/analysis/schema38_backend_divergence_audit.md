# Schema38: first forced divergence and later incompleteness

The first observed XGrammar/llguidance divergence is final token 196 (zero-based index 195), after their shared prefix ends at `symbols.internal.mySymbol.type = "tchmi:`. This is a **native underacceptance difference**: XGrammar blocks the schema-valid suffix `My`, whereas llguidance permits it. It does not by itself establish why the later XGrammar whitespace loop occurs. The XGrammar-selected exact string `tchmi:` is also valid under the original schema.

The saved normalized schemas and reasoning hashes are identical. The original internal-symbol type schema is string, minLength 6, pattern `^tchmi:`. Because that pattern has no end anchor, it permits `tchmi:MyType`. The prefix itself is six characters, so minLength 6 adds no further restriction.

At the shared 195-token prefix, reconstructed CPU native masks show:

| Candidate | Token ID | XGrammar | llguidance |
|---|---|---|---|
| `My` | 5050 | Blocked | Allowed |
| `M` | 44 | Blocked | Allowed |
| `a` | 64 | Blocked | Allowed |
| Closing quote | 1 | Allowed | Allowed |
| Actual X token: closing quote/comma/CRLF | 4723 | Allowed | Allowed |

XGrammar permits 26 next tokens there; llguidance permits 147,125. XGrammar chooses token 4723 (`",\r\n`), closing the value at `tchmi:`. llguidance chooses token 5050 (`My`), then `Type`, yielding `tchmi:MyType`.

The raw records have no saved decision masks (`decisions=[]`), so these are native CPU reconstructions using the saved normalized schema and exact Qwen token IDs. They do not reveal model probabilities. No raw output, runtime or representation input was modified, and no GPU was used.

## Isolating the pattern difference

A minimal native CPU check with only `{"type":"string","pattern":"^tchmi:"}` reproduces the result: XGrammar accepts `"tchmi:"` but rejects `"tchmi:MyType"`; llguidance and the original oracle accept both. Adding minLength 6 produces the same result. The XGrammar compiled rule is `root_1 ::= Regex("^tchmi:", json_string=true)`.

Thus the difference is reproducible without the rest of schema38 and without the combined-length warning. XGrammar reports that it ignores minLength when combined with pattern, but that length is redundant here because the required prefix already has six characters. The observed issue is the prefix pattern's effective full-match treatment, which rejects permitted suffixes. This is a representation underacceptance finding distinct from the attempt's incomplete status.

## The later whitespace loop is independently live

After token 224, XGrammar has completed the unknown property name `readonly”: false` and is waiting for its colon. The smart U+201D quote is a character inside that key, not a JSON string delimiter. The remaining **3,872 tokens are entirely whitespace**, adding to a trailing whitespace suffix of 7,747 characters.

Native mask replay after tokens 224, 225, 234 and 4096 permits a colon, space, LF and CRLF. It blocks a closing brace, comma or bare value at that state. Each inspected mask permits 465 tokens. The generator repeatedly picks legal whitespace instead of the available colon.

Appending `:true`, closing the symbol containers, and supplying the remaining required root fields yields a complete document accepted by **both XGrammar through EOS and the original validator**. This was a CPU counterfactual recognition probe, not a repair or a new generation. The prefix is therefore not a dead end.

## Why llguidance's unusual output is formally valid

Its type value is `tchmi:MyType`. The smart-quote text is parsed into extra property names such as `value”: 42, ` and `readonly”: false`, rather than the exact optional known names value/readonly/persist. This symbol object is open and requires only type, so those extra keys are allowed. The raw llguidance output parses and passes the original validator.

## Interpretation

There are two distinguishable observations: (1) XGrammar blocks an originally valid type suffix at the first actual token divergence; (2) its later generation spends its budget on legal whitespace while a valid exit remains available. **The audit does not establish that (1) caused (2)** or that permitting My would necessarily prevent the loop. Exact `tchmi:` is itself schema-valid, and no model logits or counterfactual model rerun were recorded.

The appropriate unchanged attempt statuses are XGrammar incomplete/final_token_budget and llguidance valid. The XGrammar prefix-pattern underacceptance should also be disclosed separately when reporting representation fidelity.

Detailed raw hashes, versions, isolated probes, masks and the full diagnostic completion suffix are in [schema38_backend_divergence_audit.json](schema38_backend_divergence_audit.json). Raw records: [XGrammar](../raw/6d3cb30842a9ff13142da948/final.json), [llguidance](../raw/d4f9cd570813eba98f8cf045/final.json). Runtime/representation inputs and raw attempts were not modified. No GPU or language model was loaded for this audit.
