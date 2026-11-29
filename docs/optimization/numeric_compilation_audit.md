# Numeric compilation audit — 2026-11-29

The trailing-zero spelling fix exposed an intermediate-state explosion for broad integer domains. This is independent of conditional composition. The original M-eval293 process ended after approximately 188 seconds, but its wrapper discarded the return code: its exact exit cause remains unknown and is not established as OOM or timeout.

## Isolated evidence

Production profile: 16 significant digits, orders -12 through 12. CPU-only, compile.exe byte allowance 8192. Each subprocess ran under `/usr/bin/time -l`, with stdout, stderr and return code saved in `/tmp/numeric-compilation-audit`. Prior comparison used an isolated source copy with only numeric_profile_language.ml restored from b06df71f0's parent. No runtime or schema changes.

| Schema | Current seconds / peak RSS MiB | Prior seconds / peak RSS MiB | Current final states |
|---|---:|---:|---:|
| integer, 0..10 (M293 score) | 0.099 / 11.7 | 0.371 / 4.3 | 114 |
| number, 0..100 (M293 percent) | 0.071 / 28.1 | 0.066 / 27.5 | 161 |
| number >=0 (M293 depth) | 0.195 / 55.4 | 0.151 / 52.9 | 119 |
| integer, 0..100 (diagnostic) | 0.069 / 44.2 | 0.007 / 4.6 | 156 |
| integer, 0..1000 (diagnostic) | 0.497 / 285.0 | 0.007 / 4.9 | 194 |
| integer >=0 (M293 weld_defects) | Not deliberately rerun pending fix | 0.023 / 11.1 | — |

All measured subprocesses returned 0 with compiled artifacts. Single-run timings include process startup and are diagnostic, not performance-study estimates (the prior score run includes cold startup).

## Mechanism

Allowing trailing zeros enables integer coefficient branches with divisor 10^k and negative exponent -k. The coefficient digit DP stores the full prefix residue modulo that divisor. Many distinct prefixes have identical permitted suffixes, yet remain separate states until later minimization. For an eight-digit coefficient divisible by 10^4, thousands of four-digit prefixes all admit the same suffix `0000`. Retaining those different residues is unnecessary. Increasing the bounded integer range from 100 to 1000 grows memory substantially despite a small final DFA.

The exact sufficient residue at a position with R remaining digits is modulo d/gcd(d,10^R): two prefix residues equivalent modulo this quotient have identical `(prefix*10^R+suffix) mod d` for every suffix. Bound-tightness and decimal-point position remain separate state components. This admits an exact state quotient before exploration, preserving every accepted spelling. At R=0 the modulus is d, preserving divisibility at acceptance.

## Next change

Apply this exact residue quotient in coefficient construction; preserve canonical spelling/capacity behavior and the trailing-zero acceptance regression. Verify isolated production-profile domains before compiling the full M293 schema. No arbitrary time, state, or memory rejection threshold is proposed.

## Implemented and verified

The coefficient DP now stores the exact quotient residue described above. No spelling, numeric profile, or canonical uniqueness restriction changed.

| Fixed probe | Wall seconds | Peak RSS MiB | Exit / result |
|---|---:|---:|---|
| integer 0..1000 | 0.014 | 11.0 | 0 / compiled, same 194 final states |
| integer >=0, production profile | 0.107 | 27.4 | 0 / compiled |
| Full original M-eval-293, production profile | 0.277 | 61.6 | 0 / compiled |

Full task input: `experiments/results/20261129_targeted60_l40s/report/tasks/M-eval-293.json`, schema field. The broad probe followed successful bounded probes. Full-task success followed broad-probe success. Original failed-process exit cause is still unknown; this fix removes the independently reproduced numeric construction regression.

Validation: 34 Python tests passed across numeric_profile, distinct_numeric, numeric_exclusions, numeric_contains, numeric_conditionals; `dune runtest --root implementation` passed. Added production-profile broad-integer and mixed divisibility/bound regressions; retained trailing-zero/native-EOS and canonical capacity tests. The temporary probe files are reused for the fixed results; baseline measurements are recorded in the table above.
