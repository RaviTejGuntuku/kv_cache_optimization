# Native stream runtime cost: B-kb_1028_Normalized

Read-only CPU diagnostic; no runtime edits, GPU deployment, schema rejection, or new cutoff. The GPU's high native-process CPU usage is consistent with expensive mask queries, not evidence by itself of nontermination.

## Measured decomposition

Local Mac, saved original targeted60 prepared artifact, actual 151,936-entry Qwen vocabulary, three unchanged-state mask queries per position. Times include native IPC and JSON result transfer. Local runtime includes the boundary-whitespace fix; the running GPU uses the earlier frozen source. These are diagnostic timings, not a fair CPU/GPU performance comparison.

- Native setup: **0.0387 s**.
- Vocabulary registration: **0.4310 s**.

| Position | Live continuations | Legal tokens | Mask seconds (three queries) |
|---|---:|---:|---|
| After `{"provisioner":` | 2 | 825 | .0211, .0098, .0101 |
| Inside first string, after opening quote | 1 | 147,138 | .4986, .4966, .4945 |
| After `"kubernetes.io/aws-ebs"` | 12 | 440 | .0201, .0211, .0208 |
| Inside next optional/open key | 10 | 147,084 | 1.3584, 1.3623, 1.3517 |

Advancing the supplied prefix between these points took only .0013–.0028 s. The expensive work is the mask query that tests many possible tokens, not accepting the actual chosen token. One hundred queries at 1.36 seconds would consume about 136 CPU seconds, without any setup stall or combinatorial explosion. This is illustrative scaling, not a reconstruction of the GPU's unknown pre-checkpoint token sequence.

## Source-level explanation

`StreamFrontier::mask` traverses the vocabulary trie. For every viable trie edge it copies the frontier and calls `byte`; each byte calls `normalize`. Normalization repeatedly checks completion feasibility, walks continuation frames, serializes a state key, and deduplicates states. Open strings/keys admit nearly the entire vocabulary, so the trie still traverses almost every token's viable byte prefixes. A single live continuation is already expensive; ten alternatives increase that cost.

The initial key position has only 825 legal tokens and prunes most trie branches early. The post-value position has more live alternatives than the open-key position but remains cheap because punctuation prunes the vocabulary. Thus live-branch count alone is not a useful performance predictor. The saved artifact has 33 string nodes, 14 object nodes, 13 unions, and open objects, creating repeated opportunities for broad masks.

Unchanged-state repeated queries cost essentially the same: the current path does not reuse a completed mask for the same frontier state. Also, native event generation probes 256 single-byte continuations and accepted-token processing first checks a copy then repeats acceptance. These are identifiable redundant computations, but this experiment does not separately attribute time to each function; it is stage timing rather than a sampled stack profiler.

## Evidence-supported optimization directions (not implemented here)

1. Cache exact frontier masks keyed by the complete relevant state, including remaining limits and exclusion sets. Identical repeated queries must return identical masks. Do not ignore state-dependent uniqueness or completion reservations.
2. Reuse tokenizer/DFA transitions for single-domain interiors; avoid re-running general stack normalization for each trie byte when it cannot cross a lexeme boundary. Cross-boundary tokens still need the full interpreter.
3. Cache immutable suffix/frame costs and structural state identities instead of rebuilding equivalent serialization and cost sums per hypothetical byte.

None requires arbitrary plan-size rejection or reduced semantic coverage. Their correctness and actual hit rates need testing before implementation claims.

Reproduce: `PYTHONPATH=. .venv-structured-gen/bin/python experiments/analysis/stream_runtime_cost_probe.py`. This helper never generates model output; it supplies known prefixes for diagnosis. Runtime SHA-256: `d83e0e02b3b14647bac537fb7f0c3d7ffa8bed23b78d5dcc1e197da0dd1a11ff`. Initial-position raw measurements also reside locally at `experiments/results/20261129_native_stream_mask_cpu/bkb1028_boundary_initial.json`.
