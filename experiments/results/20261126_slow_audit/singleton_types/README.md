# Singleton type normalization and final CloudFormation observation

Commit `203b5642` normalizes `type:["string"]` to the same typed AST constructor as `type:"string"` (likewise for other singleton primitive types). Empty, duplicate, and unknown type arrays remain invalid; multi-type arrays retain their previous behavior. Original source descriptions remain available for model-facing options. Native tests and compiler build pass.

The extracted Transform diagnostic now compiles. This is a diagnostic variant, not a new benchmark acceptance count.

The unchanged **whole CloudFormation schema remains unresolved**: after passing the prior singleton-type branch-proof blocker, the compiler reached artifact emission and consumed excessive memory. A live sample at42.9s showed10.7GB physical footprint, dominated by `Emit.integer`, `Array.to_list`, and GC marking. The run was manually stopped at71.17s; final resource accounting reports **13,026,404,000-byte peak physical footprint**, despite only1,433,698,304-byte maximum RSS. On this8GB host, RSS alone is an inadequate safety indicator because compression/paging masks the physical-footprint growth.

No artifact bytes were written. Do not count this as successful compilation, a schema rejection, unsatisfiability, or a timeout-policy result. Source/profile/8,192-byte output/128 recursion limits were unchanged. `result.json`, `cloudformation-time.txt`, and `cpu-sample.txt` preserve the evidence.

The next concrete issue is **serialized plan/domain expansion**, not another regular-expression preparation problem. The earlier flag artifact already demonstrated1,156 identical numeric DFA payloads comprising98% of its bytes. Sharing immutable prepared domains saves construction work, but `Emit` still rebuilds JSON transition arrays at each use. A coordinated domain-table/reference representation—or equivalent serialization sharing—must address that separately. No artifact-format or runtime changes were made here.

This CPU compiler postdates the frozen remote GPU build. All CPU jobs were stopped after this observation; no further long run was launched.
