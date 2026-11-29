# Experiment 1 local setup audit

Measured locally on Apple M3, with pinned Qwen3-8B tokenizer bytes. No model
weights or GPU. Each task/system used a fresh process and disabled schema cache.
These are single observations, not formal timing guarantees or OS-disk-cold runs.

Our path uses the **production strict defaults**: 256 default value bytes,
16 items, 16 properties, 128 key bytes, 128 recursive calls, and unconstrained
JSON depth 3. Numeric profile comes from the production sequential entry point.
This is intentionally different from the smaller earlier CPU adversarial profile.
Native masks and syntax shadow masks are both prepared (mode 2, mass measurement
on), so the setup audit includes the masking ablation's preparation needs.
Reasoning changes model inference, not this compiler measurement.

Times below include Python process/import startup, local tokenizer load, schema
compilation, certification, and tokenizer mask preparation. R means rejection,
not successful preparation. Baseline rejections and our certification rejections
are preserved with detailed reasons in the raw JSON. A per-task watchdog records
setup-cap-exceeded separately; none fired. It does not change production compiler
policy. Generation time is not included or bounded by this measurement.

| Task | Cap (s) | Ours wall (s) | XGrammar wall (s) | llguidance wall (s) |
|---|---:|---:|---:|---:|
| S06 | 120 | 5.36 | 3.64 | 3.38 R |
| S07 | 120 | 4.19 | 2.93 | 3.46 R |
| S11 | 120 | 6.26 | 4.18 | 3.74 |
| T01 | 120 | 10.72 | 3.33 | 3.48 |
| benchmark-control-04 | 120 | 10.99 | 3.39 | 3.48 |
| S10 | 180 | 4.30 | 2.94 | 3.33 R |
| T06 | 180 | 11.11 | 3.89 | 3.39 R |
| T12 | 180 | 7.13 | 3.06 | 3.44 R |
| benchmark-control-19 | 180 | 2.93 R | 2.90 | 3.44 |
| B-kb_451_Normalized | 300 | 3.00 R | 4.18 | 3.42 |
| benchmark-stress-12 | 600 | 42.80 | 9.60 | 3.27 R |
| benchmark-stress-26 | 600 | 3.26 R | 4.48 | 3.45 R |

## Findings

- All 36 setup attempts finished below the corresponding task cap.
- Ours: 9 ready, 3 certification rejections. Maximum cold process wall time
  42.80 seconds (stress-12); its mask preparation takes 39.60 seconds. Source
  compilation plus static certification stays below 0.93 seconds in all 12 cases.
- XGrammar: 12 ready, maximum wall time 9.60 seconds.
- llguidance: 5 ready, 7 rejected promptly, maximum wall time 3.75 seconds.
- Our control-19, B-kb_451_Normalized and stress-26 reject because derived worst-case
  construction exceeds the native 100 MB artifact size representation. These
  schemas passed the earlier, smaller finite-domain profile. Fast rejection is
  not readiness. Resolve or explicitly choose/freeze the generation profile
  before launching the full real-model experiment; no limits were silently
  reduced to make this audit pass.

The proposed time caps have ample compilation headroom on this host. This does
not establish that generation fits in the remaining time, nor that another host
or tokenizer has the same setup latency.
