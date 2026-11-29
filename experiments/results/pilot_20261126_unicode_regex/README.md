# Unicode wildcard/complement CPU checkpoint

CPU evidence only; no learned generation or GPU comparison is claimed.

- `supplemental-summary.json`: 19/25 unchanged supplemental schemas compile;
  six explicit errors remain. D14 is newly accepted. This includes D24, whose
  historical expected-rejection label remains visible; D12 is still blocked.
- `d14-cpu-probes.json`: authored valid DataPackage fixture traverses 58 handoffs;
  invalid hash and media-type fixtures produce `MODEL_OUTPUT_INVALID`.
- `focused-regression.log`: 28 tests pass, including independent ECMAScript
  semantics, Unicode wire boundaries, native masks, Draft-04 and fixture probes.
- `verified-full-regression.log`: authoritative final full regression, 351 tests
  pass in 170.205 seconds.
- `verified-sanitizer-regression.log`: the regex suite against rebuilt sanitized
  runtime and mask-server binaries: 13 tests pass in 10.089 seconds. `sanitizer-regression.log` retains the first
  attempt, whose old mask-server binary rejected the DFA mask kind.
- `full-regression.log`: earlier development run, retained for transparency;
  its only error was a stale test expecting D14 compilation to fail. The test was
  updated after verifying newly supported behavior.

The fixture provider originally encoded integer 1000 as 1e3, correctly rejected
by the Draft-04 integer DFA. Fixture-only spelling selection now consults the
DFA and uses digits when needed; this does not modify learned responses or retry
generation. The source schema and valid fixture are unchanged.

Build and OCaml tests: `opam exec --switch=default -- dune runtest --root implementation`.
