# Did the 26 November run revisit the earlier failures?

No: it was a new implementation development suite, not a regression run of the original failure study. Its 25/25 generation result is not evidence that those earlier failures have been resolved.

| Earlier suite | Overlap with the new 30-task suite |
|---|---|
| Original 44-schema study (12 November), with continuations (13 November) | **0/44 unchanged whole schemas**. All 37 schemas with at least one non-valid outcome across the old models/modes remain untested in this comparison. |
| Separate 14-task diagnostic suite (25 November) | **2/14 schemas and requests**: S01→T06 and S05→T07. Other experimental settings/policies are not asserted identical. |
| S02: fixed-order XGrammar exhausted 2,048 tokens | Not rerun. |
| S11: structural-output comparison at 128 tokens | Not rerun. The new run's 2,048-token cap cannot stand in for this condition. |
| S12: plain decoding violated negation | Not rerun. |

The audit compares parsed schema contents using deterministic hashes, not labels or superficially similar feature names. The original study's post-follow-up outcomes are checksum-verified by the existing viewer loader. A non-valid outcome includes explicit rejection and noncompletion, not just an invalid completed document. See `gpu30_prior_failure_coverage.json` for every source schema, failure category and overlap.

The new [task browser](http://127.0.0.1:8771/gpu-comparison) exposes the omission prominently and links each earlier failure schema to its original saved outputs. These earlier failures should be evaluated explicitly before making regression-repair claims; no new GPU run was initiated for this website update.
