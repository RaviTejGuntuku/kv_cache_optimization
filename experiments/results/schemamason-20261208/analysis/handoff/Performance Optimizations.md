# Performance optimizations implemented

These changes preserve the LLM prompt sequence and legal choices. They optimize mask processing and move reusable work into schema preparation. The published GPU latency graphs are from the frozen run **before these optimizations**.

| Change | Why it reduces runtime work | Evidence / commit |
|---|---|---|
| Compute mask diagnostics on the original CPU mask, upload once, reuse one argmax | Removes avoidable device-to-host transfer and repeated scanning/selection | 27 targeted CPU tests; `ff12100e8` |
| Remove scalar-logit clone and masked-output copy; share the CPU mask snapshot | Reduces memory traffic and repeated hashing/count/EOS work while retaining the same probability calculation | 13 mask tests; `3c0e2c82a` |
| Transport masks as compact little-endian hex bitsets instead of JSON boolean arrays | Far fewer IPC payload bytes and less Python parsing/object allocation; old runtimes remain supported | 46 targeted tests, native old/new masks compared at scripted token states; `836701bfc` |
| Prepare index wires, resolved menu domains and literal membership sets once per schema | Removes repeated codec construction/domain resolution from generation; amortizes cost across resident requests and disk-loaded artifacts | 24 targeted tests, repeated requests and exact token/diagnostic equivalence; `f60045a34` |

Preparation now retains ordered index strings and literal lookup sets, so it uses some additional per-schema memory. Dynamic menus/exclusions remain request-specific. This follows the preference to spend more preparation time to reduce runtime cost for a fixed schema.

## Measured CPU component improvement

For a synthetic 131,072-entry mask:

- Payload: 767,720 → 32,818 bytes, approximately **95.7% smaller**.
- Median JSON decode + CPU mask construction + hash: **6.374 ms → 0.103 ms**, approximately **61.8× faster for that component**.

The raw measurements are in `mask-transport-cpu-benchmark.json`. This excludes native mask computation/encoding, IPC transit and GPU execution. It is not an end-to-end latency speedup. No post-optimization GPU run or CUDA equivalence check was performed on this Mac.

## Remaining bottlenecks and next measurements

Many separate field questions still require sequential model calls and incremental prefill over growing history. KV is already reused within a document. Native mask timing also includes transport/processing overhead, and host/GPU timing regions overlap; they cannot be summed as independent components.

The next meaningful measurement is a matched GPU comparison with the exact same model, prompts, decoding settings and tasks, checking prompt/output trajectories as well as latency. Measure preparation/load, prefill, decode, masking and validation separately. Evaluate resident artifact reuse as its own serving regime for all methods. Tighter AOT context bounds are a separate coverage improvement, not a measured latency gain.

Final serialized-output validation (`6a4a64d47`) is a correctness fix, not a speed optimization: the exact returned JSON is independently parsed and schema-validated, including duplicate-key/nonfinite rejection. No output repair is performed.
