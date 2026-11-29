# RAG Reuse Bandwidth Diagnostic

- **Validity:** `ACCEPTED - BANDWIDTH-AWARE PILOT`
- **Result ID:** `20260715_rag_reuse_bandwidth_v2`
- **Workload:** `hotpotqa_rag_reuse_pilot_8req`
- **Model:** `mistralai/Mistral-7B-Instruct-v0.2`
- **GPU:** NVIDIA A100 80GB PCIe
- **Concurrency:** 1
- **Systems:** LMCache exact prefix; LMCache + CacheBlend
- **Replicates:** 1 per system (diagnostic, not a final statistical result)

## Workload

The workload contains two independent three-document sets. Requests 0 and 4
are first-touch seeds. The six measured reuse requests include same-order,
partial-permutation, full-permutation, and approximate-document cases.

| Request | Pattern | Document reuse eligible |
|---|---|---:|
| `rag_req_0000` | group 0 seed | no |
| `rag_req_0001` | same order | yes |
| `rag_req_0002` | partial permutation | yes |
| `rag_req_0003` | same order with approximate document | yes |
| `rag_req_0004` | group 1 seed | no |
| `rag_req_0005` | full permutation | yes |
| `rag_req_0006` | full permutation with approximate document | yes |
| `rag_req_0007` | full permutation with approximate documents | yes |

## Validity Gates

The analyzer independently reconstructs reusable objects from request history.
Both system runs passed all gates:

1. Exactly six requests have reusable non-prefix documents.
2. Requests 0 and 4 are excluded from document-headroom summaries.
3. Request 0 has zero cached tokens and no preload, ruling out warmup leakage.
4. Request 4 preloads only the previously seen shared prefix, never its
   first-touch documents.
5. Every document-reuse row has positive materialized KV tokens, bytes, and
   materialization time.
6. Recorded bytes equal `materialized_tokens * 131,072 bytes/token` for every
   accepted row.

## Pilot Results

| Metric, six document-reuse requests | LMCache exact | CacheBlend |
|---|---:|---:|
| Materialized KV bytes | 559,939,584 | 931,790,848 |
| Total HBM materialization time | 25.96 ms | 134.17 ms |
| Aggregate effective materialization rate | 20.09 GiB/s | 6.47 GiB/s |
| Mean HBM materialization time/request | 4.33 ms | 22.36 ms |
| Mean total KV load time/request | 4.34 ms | 34.67 ms |
| Mean repair compute/request | 0 ms | 12.04 ms |
| Mean counterfactual TTFT saved | 4.40 ms | 20.94 ms |

The ordering behavior is visible in the raw data. Exact-prefix reuse retrieves
1,424 tokens for the same-order request, 720 for a partial permutation, and
only the 352-token shared prefix for full permutations. CacheBlend retrieves
non-prefix KV for the full permutations. Its actual transfer volume is lower
than the scheduler's cached-token count in approximate cases: request 6
materializes 1,036 of 1,492 advertised tokens, and request 7 materializes 757
of 1,159.

## Interpretation

`oracle_hbm_effective_gib_per_s` is application-level KV materialization
throughput: actual KV bytes divided by the measured CPU-to-HBM materialization
region. It is the correct denominator for prefetch capacity calculations, but
it is not PCIe wire-rate utilization. Nsight Systems is still required to
separate CUDA memcpy activity, zero-copy/kernel-mediated movement,
synchronization, and overlap with model kernels.

Use `analysis/oracle0_vs_baseline_per_request.csv` for per-request bytes,
tokens, materialization time, total load time, repair time, effective GiB/s,
and counterfactual latency. The two bandwidth plots show transfer time versus
materialized MiB and effective GiB/s by request.
