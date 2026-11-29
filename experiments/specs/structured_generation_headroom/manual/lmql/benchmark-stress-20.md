# Task 20 — haptic events

Original: `experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-20.schema.json`; draft-07, independent jsonschema 4.25.1 without FormatChecker.

| Requirement | Handwritten native encoding |
|---|---|
| Root Metadata/PatternList, Metadata Version=2 | Fixed required structure and singleton literal |
| PatternList min1, AbsoluteTime nonnegative, Pattern length1–16 | Native iterative control flow, count-limited closing choice and integer regex |
| Event Type transient/continuous, nonnegative RelativeTime | Native finite regex choices and integer regex |
| Transient optional Duration fixed48 | Model-selected optional literal; omission retained |
| Continuous required Duration1–5000 and Curve | Branch control flow and native bounded integer regex |
| Parameters Intensity0–100, conditional Frequency [-50,150]/[0,100] | Native branch-specific integer regex |
| Curve length4–16; required Time/Intensity/Frequency bounds | Native count control, literal required fields and integer regex |
| Optional Index0–2 and transient Curve | Separate model-selected presence choices |
| Every open object | Native comma/closing-brace choice, unique canonical key generation excluding recognized keys, unrestricted JSON child query |

Descriptions about chronological ordering and defaults are not assertions. Fixed key order and whitespace, and canonical integer spellings, preserve decoded values. All arrays retain the schema's full admitted lengths; unknown fields can hold arbitrary finite nested JSON without a depth cap.

Upstream compilation and native scalar derivative probes passed. Tiny-Qwen CPU fixtures for both transient and continuous events validated against the original oracle; the continuous fixture exercises four required curve points. An initial multi-level inline-macro implementation stalled; the saved program uses a single named-context stack and ordinary native Python SDK calls for arbitrary extra values. No decoder/compiler changes or retries were introduced. Broad open-extra and maximum-length runtime probes remain audit work; these passing fixtures alone are not exhaustive coverage evidence. No GPU run occurred.
