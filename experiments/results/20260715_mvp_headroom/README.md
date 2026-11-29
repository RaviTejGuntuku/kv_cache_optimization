# RAG Headroom MVP

- **Validity:** `INVALID - DO NOT USE FOR HEADROOM CONCLUSIONS`
- **Result ID:** `20260715_mvp_headroom`
- **Workload:** `hotpotqa_rag_aligned_pilot_16req`, first 8 requests
- **Concurrency:** 1
- **Comparisons:** Oracle 0 vs LMCache exact; Oracle 0 vs LMCache CacheBlend

This run is invalid for two independent reasons:

1. The eight sampled requests contain 24 distinct document objects. Only the
   system prefix repeats, so the workload does not exercise RAG document reuse.
2. Warmup used request zero, and LMCache's CPU cache was not cleared by
   `reset_prefix_cache(reset_connector=True)`. Request zero therefore reports
   1,536/1,735 cached tokens and dominates the old means.

The old oracle also declared first-touch documents reusable and preloaded them.
The corrected analyzer independently reconstructs reuse from request history
and rejects this result at request zero with a reusable-object accounting
mismatch.

Superseding workload: `hotpotqa_rag_reuse_pilot_8req`. It has two document-set
seeds and six reuse requests spanning same-order, partial-permutation,
full-permutation, and approximate-chunk cases.

The `rag_c1/` directories are retained as diagnostic evidence only. Their plots
and summaries are invalid. `cacheblend_sanity/result.json` is a separate
instrumentation sanity check. Its adjacent Nsight profile and the queue
experiment's Nsight profile are failed captures and must not be used as runtime
traces.

The attempted concurrency-8 queue run completed 16/16 requests but did not
export vLLM's internal queue timestamps. It is retained under the lifecycle
guard sync directory as a failed instrumentation attempt, not as queue-window
evidence.
