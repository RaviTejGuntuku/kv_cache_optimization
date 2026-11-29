# LMQL pilot incompletes: observed causes

All five non-warm LMQL requests exhausted exactly 4,096 generated proposal tokens. These results belong to frozen release `6d6de71a`, Qwen3-8B BF16 SDPA on H100, and the resident upstream Transformers backend with native 16-token chunks. They are not a general LMQL-headroom claim.

| Task | Last active field | Final calls | Total prefill tokens | Discarded non-EOS proposals, at least | Attribution |
|---|---|---:|---:|---:|---|
| 10 | modulesContent.$edgeAgent.properties.desired.schemaVersion (AGENT_VERSION string) | 256 | 1,137,395 | 15 | Legal, unbounded string |
| 35 | parameters.pii[0].json.schemaCriterion (third Iglu component) | 257 | 847,859 | 233 | Native enum violation, then legal Iglu-component loop |
| 38 | basePath (BASE string) | 256 | 2,634,887 | 15 | Legal, unbounded string |
| 40 | input.<generated unknown key> (integer DIGITS in native JSON syntax query) | 257 | 2,146,015 | 40 | Legal unknown key and unbounded number |
| 44 | areas[0] (integer DIGITS in native JSON syntax query) | 257 | 2,106,712 | 15 | Manual encoding late-check gap; not native bug |

**10 and 38:** the first `schemaVersion` (4,081 decoded characters) and `basePath` (4,091 characters) are unrestricted strings. Both remain open while the model repeats text. No obvious wrong committed field or native overaccept is observed in these traces.

**35:** final call 6 commits an empty branch key instead of `pojo` or `json`. The saved regex rejects that value under fullmatch, but the pinned native prefix derivative admits it and permits termination. Later, 3,820 tokens grow the unbounded third Iglu component; the third slash/version boundary never arrives. Keep the primary incomplete result with this separate known native enforcement violation.

**40:** the HTTP-looking text became one valid escaped, unknown property name inside `input`, followed by a 4,016-digit integer. The open HTTP alternative permits that unknown key. A diagnostic completion of this input, combined with valid remaining components, passes the original oracle. The input object never closes and its completed-value guard is never reached; this is not evidence of escaped transport corruption.

**44:** final call 2 selects numeric `areas[0]` beginning with `6`, although the original schema requires an object. The syntax-only `json_array` helper intentionally allows numbers; `check44_areas` runs only after the entire array completes. The 4,080-digit item therefore demonstrates the manual representation’s delayed-check guidance gap, **not a native LMQL constraint bug**.

The dominant suffixes are genuinely appended to subsequent model inputs, rather than repeatedly rejected proposals. Discard bounds compare complete proposal-token prefixes with subsequent prompt growth and exclude sampled EOS. Canonically reencoded document tokens include forced scaffold and can merge token boundaries; they are not an exact retained-generation count. Exact counts, prefix checks, source hashes and qualifications are in the companion JSON.

No frozen code, manual representation or GPU job was changed. No incomplete attempt was repaired or rescored. Native enforcement, deliberate late guards and legal unbounded values must remain separate explanations; the five outcomes do not support “all native bugs” or a universal “0/5 LMQL headroom” conclusion.
