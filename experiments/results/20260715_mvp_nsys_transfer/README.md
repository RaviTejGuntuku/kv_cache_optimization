# Nsight H2D Transfer MVP

- **Result ID:** `20260715_mvp_nsys_transfer`
- **Hardware:** NVIDIA A100 80 GB PCIe
- **Profiler:** Nsight Systems 2024.6.2
- **Design:** 1, 2, 4, 8, 16, 32, and 64 KV blocks per H2D batch; idle,
  prefill-like, decode-like, and mixed GPU-state proxies; three repetitions
- **Validation:** 84/84 copies passed integrity checks

Median bandwidth plateaus near 22-23 GB/s for idle, prefill-like, and
decode-like states. Mixed work plateaus near 19-20 GB/s. Use the median as the
capacity envelope and retain the min/max range as evidence of occasional
submission or scheduler stalls.

The GPU states are synthetic load proxies, not full-runtime inference states.
The valid Nsight capture is `full/profile.nsys-rep`; the exported SQLite and
CUDA/NVTX/OSRT statistics are in the same directory.
