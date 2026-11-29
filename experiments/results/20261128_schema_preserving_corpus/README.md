# Background schema-preserving compilation audit

Started after all12 Experiment1 gate tasks compiled successfully using the same
frozen compiler snapshot. This is CPU compilation only; no model inference or
new GPU allocation. Two workers, no automatic compilation timeout.

- Source manifest: experiments/specs/schema_preserving_corpus/tasks.jsonl
- 2386 benchmark/id/hash identities, 2284 distinct schema hashes.
- Five unavailable ExtractBench source files are excluded in the manifest inventory.
- Frozen executable: compiler.snapshot (hash in metadata.json).
- Gate results: gate_results.json.
- Live status: progress.json; per-case results: results.jsonl; stdout: run.log.
- Each case retains its exact input and diagnostics under cases/.
- Successful artifacts are not retained; they can be reproduced with the frozen
  executable and saved input. Response hashes and byte counts are recorded.

The screen is independent of actual compiler outcomes. A feature candidate is not
an independent satisfiability proof. Rejections need semantic review; unexpected
acceptances need policy review. Do not change expected status solely to match the
compiler. Resource-profile failures are distinct from unsupported features.

Corrections require a regression test and a separate recheck cohort with a new
compiler hash. Never overwrite this snapshot/results or mix compiler versions.
A thread heartbeat reviews progress every15 minutes and continues justified fixes;
it should pause after all results have a supported disposition or tested fix.

Resume if interrupted (do not launch a second copy while the PID is live):

```sh
.venv-structured-gen/bin/python -m implementation.audit_schema_preserving_corpus \
 --tasks experiments/specs/schema_preserving_corpus/tasks.jsonl \
 --output experiments/results/20261128_schema_preserving_corpus --workers 2 --resume
```

Initial pilot:16 small original schemas compiled before scaling up. The gate
then verified all12 selected Experiment1 schemas against this exact snapshot.
