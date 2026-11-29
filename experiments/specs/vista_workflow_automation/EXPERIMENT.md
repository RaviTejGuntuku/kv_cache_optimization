# Vista Workflow Automation

## Status

Approved for implementation by the user on 2026-09-25. The first vertical slice
targets the Headroom 2 extension pilot, uses SSH multiplexing without requiring
a dedicated key, rejects dirty source unless explicitly acknowledged, and uses
a 120-second default monitoring interval.

The first local implementation is complete. Its operating guide is
`docs/vista_pipeline_automation.md`. It is statically validated but not yet
Vista-pilot validated.

## Objective

Reduce a normal Mac-to-Vista experiment cycle to:

1. one interactive Vista authentication per working session;
2. one explicit user submission of each pilot or full GPU job; and
3. no further intervention unless authentication expires, a correctness gate
   fails, or the run reaches a decision that requires scientific judgment.

Correctness and recoverability take priority over minimizing prompts. The
automation must never make a failed or incomplete run look successful.

## Current Problems

`benchmarking/setup/sync_to_vista.sh` currently creates three independent SSH
connections when the remote directory is not supplied:

1. resolve Vista's `$SCRATCH` value;
2. create the destination directory; and
3. run `rsync`.

Without an active SSH multiplexing master, TACC treats these as three logins and
requests authentication for each. The pull/analyze path opens another connection.

The execution workflow is also split across unrelated commands. There is no
durable local state recording which revision was synced, which command the user
submitted, which Slurm job owns a run ID, which artifacts were retrieved, or
which gate failed.

## Authentication Design

### Supported boundary

TACC requires MFA for a new Vista login. A Mac-side SSH key can replace the
password factor, but it cannot remove the MFA prompt. The supported automation
boundary is therefore one MFA-authenticated OpenSSH master connection that is
reused by every `ssh` and `rsync` operation in the workflow.

The orchestrator must use the exact identity
`ravitejg@vista.tacc.utexas.edu`. It must not depend on a user-created `vista`
alias.

### Session bootstrap

The local orchestrator will:

1. derive a private control-socket path inside a mode-0700 local directory;
2. check it with `ssh -O check`;
3. if absent, run an interactive `ssh -MNf` and allow the user to enter the
   currently required factors once;
4. verify the master with a no-op remote command; and
5. pass the same explicit control socket to all later SSH and rsync transports.

The master will use keepalives and a bounded persistence interval. Polling a
queued or running job will also keep the session in active use. If a laptop
sleeps, the network changes, or TACC closes the connection, the workflow moves
to `WAITING_FOR_AUTH`; it does not repeatedly trigger new MFA prompts.

### Optional dedicated client key

A passphrase-protected Ed25519 key generated on the Mac and stored through the
macOS keychain may remove the password prompt. Key installation must follow
current TACC guidance and must not replace or regenerate Vista's system-managed
`.ssh` directory. The initial version must work without this key, because SSH
multiplexing alone removes the duplicate prompts.

MFA tokens, passwords, private keys, and agent socket material must never be
written to repository files, logs, manifests, command histories, or pipeline
state.

## Proposed User Interface

Use one local, stateful command, run with the project analysis environment:

```text
.venv-analysis/bin/python scripts/vista_pipeline.py prepare --spec <run-spec>
.venv-analysis/bin/python scripts/vista_pipeline.py watch --run <run-id>
.venv-analysis/bin/python scripts/vista_pipeline.py status --run <run-id>
.venv-analysis/bin/python scripts/vista_pipeline.py resume --run <run-id>
```

`prepare` performs local validation, authenticates once, syncs a staged source
snapshot, validates the remote staging area, and prints one exact submission
command. The user runs that command. `watch` then monitors, retrieves, verifies,
validates, and analyzes the run. `resume` continues from the first incomplete
gate without repeating completed destructive or expensive work.

The first implementation should target one existing workflow, preferably the
Headroom 2 extension pilot, before generalizing to other studies.

## Immutable Run Specification

Each run is defined locally before sync by a small reviewed file containing at
least:

- study and mode (`pilot` or `full`);
- fresh run ID;
- repository commit plus an explicit dirty-tree policy;
- source snapshot digest;
- container image path and digest;
- Slurm partition, wall time, node/task count, and account if required;
- effective experiment parameters;
- expected remote result directory;
- required validation and analysis commands; and
- pilot promotion criteria.

The default policy rejects a dirty worktree. A deliberate `--allow-dirty`
workflow may instead create and hash a source manifest; it must never silently
pretend that the run corresponds to `HEAD`.

The exact run specification is copied to Vista and into the result directory.
After submission it is immutable. A retry uses a new run ID.

## Pipeline State Machine

The local state file is append-only or atomically replaced and records timestamps,
commands in redacted form, exit codes, hashes, the Slurm job ID, and gate results.

```text
DRAFT
  -> LOCAL_VALIDATED
  -> AUTHENTICATED
  -> SYNCED
  -> REMOTE_VALIDATED
  -> AWAITING_USER_SUBMISSION
  -> QUEUED
  -> RUNNING
  -> REMOTE_FINALIZED
  -> RETRIEVED
  -> LOCALLY_VERIFIED
  -> INVARIANTS_PASSED
  -> ANALYZED
  -> COMPLETE
```

Exceptional states are:

- `WAITING_FOR_AUTH`: master connection was lost; user must authenticate once;
- `WAITING_FOR_IMAGE_DIGEST`: a user-submitted non-GPU checksum job must pin an
  image that does not yet have a digest sidecar;
- `WAITING_FOR_SUBMISSION`: no verified Slurm job ID has been associated;
- `FAILED_ENVIRONMENT`: source, image, allocation, or runtime contract mismatch;
- `FAILED_JOB`: Slurm reports a non-success terminal state;
- `FAILED_ARTIFACTS`: finalization, inventory, or checksum failure;
- `FAILED_INVARIANT`: a scientific correctness check failed;
- `FAILED_ANALYSIS`: verified raw data exists but local analysis failed; and
- `CANCELLED`: user explicitly ended the workflow.

No failure state is automatically converted to success. Raw and diagnostic
artifacts are preserved.

## Stage Contracts

### 1. Local validation and staging

- Acquire a per-run local lock so two supervisors cannot own the same run.
- Confirm the design/spec for the underlying experiment is approved.
- Run targeted unit tests, shell syntax checks, and the experiment dry run.
- Capture the relevant Git state and source manifest.
- Reject reused run IDs and existing remote/local result destinations.
- Create a sync preview and reject unexpected large files, result directories,
  virtual environments, Git metadata, or external source trees.

### 2. One-session sync

- Establish or reuse the verified SSH master.
- Resolve `$SCRATCH` once and persist only the resolved safe absolute path.
- Create a fresh remote staging directory.
- Rsync through the master connection.
- Recompute the transferred source manifest remotely and compare it locally.
- Never use `--delete` in the first implementation.
- Never sync into a directory used by a running job.

This removes the current three-login behavior while adding an end-to-end source
identity check.

### 3. Submission gate

- Render a job file containing the immutable run specification and explicit
  output paths.
- Statically validate it locally and on Vista.
- Print one exact `sbatch` command and stop at `AWAITING_USER_SUBMISSION`.
- The user manually runs the command and supplies the returned job ID, or runs a
  helper whose only action is to record a job the user just submitted.
- Verify with `scontrol show job` that the job ID, user, working directory, job
  name, and submitted script match the run before monitoring it.

The automation must not call `idev`, `sbatch`, or an equivalent submission API.

### 4. Monitoring

- Poll Slurm at a conservative interval and record state transitions, not every
  identical poll.
- Use `squeue` while active and `sacct` for the authoritative terminal state.
- Tail only bounded log excerpts and retain complete logs as artifacts.
- Detect lack of progress using the launcher's timestamped stage markers, but do
  not cancel a merely slow job automatically.
- On SSH loss, enter `WAITING_FOR_AUTH` and continue after the session is
  re-established.
- On `PREEMPTED`, `TIMEOUT`, `OUT_OF_MEMORY`, `NODE_FAIL`, cancellation, or a
  nonzero exit, collect diagnostics and stop before retrieval/promotion.

### 5. Remote finalization and retrieval

- Require the expected result directory and completion manifest.
- Require GPU-side validation to pass before treating the run as finalizable.
- Pull the entire run directory into `experiments/results/` without flattening
  or pre-merging it with another run.
- Rsync may resume an interrupted transfer, but the local directory remains
  explicitly incomplete until inventory and SHA-256 verification pass.
- Keep the Vista copy until all local checks pass.

### 6. Verification and analysis

- Run `finalize_headroom_results.py --verify` with
  `.venv-analysis/bin/python`.
- Enforce `passed: true` for every experiment validation report and inspect all
  required per-invariant checks.
- Only then invoke the experiment analysis script.
- Write derived files under the run's `analysis/` directory.
- If analysis fails, remove only partial derived outputs; preserve verified raw
  inputs.

### 7. Pilot-to-full promotion

Promotion is a separate user decision. The automation may prepare a proposed
full-run specification only after:

- the pilot job completed successfully;
- remote and local artifact verification passed;
- all invariants passed;
- required traces were inspected;
- plots and summaries are numerically credible; and
- observed runtime supports the requested full-run wall time.

The full job requires a new run ID and another explicit user submission.

## Error Correction Policy

### Automatically retryable

Only idempotent operations with bounded exponential backoff:

- transient SSH command failure while the master is still valid;
- interrupted rsync transfer into the same incomplete local destination;
- read-only Slurm status queries;
- local analysis rerun after deleting only its own partial derived output; and
- remote/local manifest comparison.

Retry counts and the final failure must be visible in state and logs.

### Requires authentication

If the SSH master is dead, stop in `WAITING_FOR_AUTH`. Do not open multiple
parallel SSH attempts and do not attempt to capture or replay an MFA token.

### Requires user/scientific approval

Never automatically:

- submit, resubmit, cancel, or resize a GPU job;
- change model, image, framework, batch size, K values, repetitions, seeds,
  memory utilization, runtime limits, or validation thresholds;
- skip a failed runtime contract or invariant;
- reuse a result directory;
- delete remote raw measurements; or
- promote a pilot to a full run.

For these failures, produce a diagnosis bundle containing the failed stage,
Slurm state, exit code, bounded stderr/stdout excerpts, relevant manifest fields,
and a proposed next action. Any rerun is a new immutable run.

## Observability

Local run state should live under a Git-ignored pipeline-state directory. Each
run should expose a concise status such as:

```text
run: 20260925T...__headroom_2_extension_pilot
gate: RUNNING
job: 1234567 (RUNNING on one GH node)
last progress: measurement k=1024 direction=h2d
auth: master healthy
next automatic action: poll in 120 seconds
```

Secrets and full environment dumps are forbidden. Commands must be logged in a
redacted, reproducible form.

## Acceptance Tests

### No-GPU tests

- A fake SSH/rsync harness proves that scratch discovery, mkdir, sync, monitor,
  and pull all use the same control socket.
- One simulated authentication establishes the session; later operations do not
  create additional transports.
- A dead socket moves the workflow to `WAITING_FOR_AUTH` without a retry storm.
- Resume after interruption starts at the first incomplete gate.
- Source-manifest mismatch blocks submission.
- A reused run ID or existing result directory is rejected.
- A fake successful Slurm lifecycle reaches retrieval; every failure state stops
  at the correct gate.
- Checksum or invariant failure prevents analysis and full-run promotion.
- Interrupted rsync resumes and verifies before completion.
- No test logs contain password, token, private-key, or agent-socket contents.

### Vista smoke test

1. Authenticate once and verify the master.
2. Run a dry sync into a fresh staging directory.
3. Execute several remote no-op/status commands plus an rsync through the same
   socket, confirming no extra authentication prompts.
4. Compare local and remote source manifests.
5. Manually submit the smallest approved Headroom 2 extension pilot.
6. Let the supervisor monitor, retrieve, verify, and analyze it.
7. Confirm that a deliberate authentication disconnect pauses safely and can be
   resumed with one new MFA login.

The automation is not ready for a full study until this smoke test and a real
pilot both pass.

## Implementation Sequence

1. Fix session reuse in sync and add a session diagnostic command.
2. Add immutable run specs, local state, locking, and fake-command tests.
3. Add staged sync plus source-manifest verification.
4. Add the manual submission handoff and verified job-ID association.
5. Add monitoring, retrieval, checksum verification, and local analysis for the
   Headroom 2 extension pilot.
6. Run the Vista smoke test and approved pilot.
7. Generalize only after the pilot workflow is reliable.

Each item is a separate, tested commit.

## Decisions Needed Before Implementation

1. Whether to start with SSH multiplexing only or also install a dedicated
   Mac-side key immediately. Multiplexing alone fixes the three-prompt problem;
   the key only removes the password portion of the first login.
2. Whether the first vertical slice should be Headroom 2 extension (recommended)
   or the older combined Headroom 1/2 workflow.
3. Whether a dirty worktree should always be rejected (recommended initially)
   or permitted through an explicit hashed source snapshot.
4. The preferred monitoring interval and whether the Mac can be expected to
   remain awake during queued and running jobs.
