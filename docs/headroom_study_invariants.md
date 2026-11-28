# Headroom Study Invariants

The pilot and full studies use the same correctness gates. Pilots reduce batch
sizes, repetitions, and transfer points; they do not relax environment, cache,
scheduler, or artifact requirements. Non-identical greedy output tokens across
conditions are diagnostic only when all token counts and reuse geometry match.

Runtime checks execute at the smallest useful measurement boundary. Headroom 1
checks each turn immediately and compares LMCache with the oracle after each
batch pair. Headroom 2 checks every compute sample, DMA sample, and completed
`K`/direction group. Final validation repeats aggregate completeness checks.

## Environment

- Run on an allocated Vista GH compute node with `SLURM_JOB_ID` set.
- `nvidia-smi` identifies the NVIDIA GH200 and PyTorch reports CUDA available.
- The pinned model revision, vLLM 0.11.2, CUDA PyTorch, LMCache, compiled LMCache
  CUDA extension, custom scheduler, queue timestamp patch, and Qwen probe hook
  all pass `check_headroom_runtime_contract.py`.
- The repository, model cache, image, and result paths are readable or writable
  through the expected Apptainer binds.
- The run manifest records the repository/runtime fingerprint and effective
  study parameters. GPU jobs produce raw data only; plots are generated locally.

## Headroom 1

- The capacity probe confirms that the batch-32 final turn fits the vLLM HBM KV
  arena for the selected base unit.
- Every conversation in a cohort has a distinct first 16-token block. Exact
  prefix reuse between different conversations is therefore impossible.
- Each turn appends the complete preceding prompt and generated response before
  adding deterministic new input tokens.
- Every turn's total logical prefill length equals both the requested and
  observed decode length. For base unit `U`, the prefill/decode pairs are
  `(U,U)`, `(2U,2U)`, `(6U,6U)`, `(18U,18U)`, and `(54U,54U)`. EOS cannot end a
  request early.
- On reuse turns, vLLM must recompute the last prompt token to produce logits and
  cache matching is aligned to 16-token blocks. For a block-aligned reusable
  history of `R` tokens, the accepted hit is therefore `R - 16`. This affects
  uncached execution work, not the invariant that total logical prefill length
  equals decode length.
- LMCache stores decode KV and materializes the complete reusable history from
  DRAM, allowing only the final 16-token terminal block to be absent.
- The HBM oracle uses vLLM prefix caching without an LMCache connector and finds
  the complete reusable history in HBM, with the same terminal-block tolerance.
- Turn 1 has zero cache hits in both conditions.
- All requests enter as one cohort. No request begins decode while any cohort
  request still requires prefill.
- Queue, admission, first-token, prefill-barrier, and completion timestamps are
  present and monotonic.
- Conditions have identical batch sizes, prompt lengths, new-input lengths,
  decode lengths, and nominal reusable-block counts. Token hashes may differ.
- Per-request fulfillment time is measured from cohort release through that
  request's last generated token. End-to-end output throughput is measured as
  total decoded cohort tokens divided by cohort release-to-completion time.
- Reports include LMCache and oracle fulfillment time and output throughput,
  plus oracle request-time savings and output-throughput gain percentages.
- On every measured pair, including turn 1, the HBM oracle's end-to-end prefill
  makespan is strictly lower than LMCache's. The oracle has the same reusable
  state without transfer time, so an inversion is a hard failure rather than a
  result to average away. Turn 1 has no reusable state, so its difference is a
  condition-overhead check and is excluded from reuse-benefit interpretation.

## Headroom 2

- Batch size is one and new active blocks equal reusable blocks.
- The five-hour full profile retains all 17 K values and both directions while
  using 100 compute samples plus 10 warmups and 20 DMA repetitions plus 5
  warmups per K/direction.
- The measured scheduler chunk shape remains fixed across all samples.
- Part A contains no injected test DMA and retains the intended reusable prefix.
- Every requested K value and both H2D/D2H directions are present.
- Transfer bytes equal `K * LAYER_SLICE_BYTES`.
- Every transfer passes its byte-pattern content check.
- Every active-DMA treatment retains its corresponding no-test-DMA control.
- Each active-DMA treatment replays the exact prompt used by its paired control;
  matching prompt digests are recorded and validated.
- Target requests load the reusable base prefix with `lmcache.skip_save="true"`,
  preventing a control run from changing the treatment's initial cache state.
- Normal LMCache retrieval remains enabled during active-DMA measurements.
- Compute overlap windows are positive and slowdown values recompute exactly from
  the raw control and treatment measurements.
- Pilot Nsight traces exist for H2D and D2H and visibly contain the intended
  model/DMA overlap before the full sweep is accepted.

## Artifacts And Promotion

- Each GPU result directory contains raw JSONL, manifest, summary, validation,
  inventory, and SHA-256 files, and its GPU-side validation passes.
- After synchronization, the local inventory exactly matches the GPU inventory.
- Local analysis validates the raw rows before retaining CSV or PNG outputs.
- A failed pilot is never promoted to a full run. A failed local analysis removes
  its partial `analysis/` directory while preserving synchronized raw artifacts.
- Full results must cover all configured batches, conditions, K values,
  directions, and repetitions. Missing cells are a hard failure.
