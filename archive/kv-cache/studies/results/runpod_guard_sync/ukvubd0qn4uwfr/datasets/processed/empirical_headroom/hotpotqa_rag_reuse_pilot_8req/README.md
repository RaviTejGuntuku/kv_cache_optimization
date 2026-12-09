# HotpotQA RAG Reuse Pilot

- **Workload ID:** `hotpotqa_rag_reuse_pilot_8req`
- **Source:** HotpotQA distractor validation examples from the empirical RAG bundle
- **Requests:** 8
- **Reusable objects:** one shared prefix and two independent sets of three documents
- **Document-reuse requests:** 6

Requests 0 and 4 seed the two document sets. The remaining requests exercise
same-order reuse, partial and full document permutations, and approximate
document variants. Runtime token spans are realigned from object text using the
serving model's tokenizer before execution; the accepted bandwidth pilot uses
`mistralai/Mistral-7B-Instruct-v0.2`.

The workload is valid only when analysis derives reuse from request history.
`reusable_object_ids` in the serialized requests describes cache candidates,
not permission to preload first-touch objects.
