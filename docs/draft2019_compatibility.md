# Static Draft-2019-09 compatibility

Implemented 2026-11-26. Shared static assertions lower to the existing typed compiler, retaining the original schema. Modern `$ref` siblings remain conjunctive; they are not given Draft6/7 replacement semantics. Local anchors, static recursion, dependentRequired and homogeneous contains/count semantics are covered by oracle-based tests.

This adapter deliberately rejects recursive/dynamic reference keywords, prefixItems, unevaluated-location assertions, legacy dependencies and tuple-form items. Homogeneous-array additionalItems is ignored because it imposes no assertion in that setting. This is a static compatibility subset, not full Draft-2019-09 support. Narrowing the dialect adapter does not remove the existing Draft2020-12 constructors.

Twenty combined Draft2019/Draft6/Draft7/reference-sibling tests passed. Full44 compilation is recorded in `experiments/results/pilot_20261126_headroom44_draft2019`; original schemas were not relabeled or edited. No new model inference is claimed.
