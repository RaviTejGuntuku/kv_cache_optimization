# Vista Pilot Automation

This workflow automates the Headroom 2 extension pilot while retaining one
mandatory human gate: the user manually submits every Vista GPU job.

The automation does not invoke `sbatch`, `idev`, cancel a job, change experiment
parameters after preparation, promote a pilot, or delete remote raw data.

## What It Automates

- one reusable MFA-authenticated SSH session;
- targeted local tests and shell validation;
- isolated per-run source staging on Vista;
- local and remote SHA-256 source verification;
- immutable run specification and Slurm script generation;
- association with the exact user-submitted Slurm job;
- queue and execution monitoring;
- bounded diagnostic log collection on failure;
- resumable artifact retrieval;
- local artifact inventory verification;
- enforcement of `pilot_validation.json`;
- local analysis and required-output verification; and
- durable status under `.codex_state/vista_pipeline/`.

## First Pilot

From the repository root, prepare a fresh pilot:

```bash
.venv-analysis/bin/python scripts/vista_pipeline.py prepare
```

Preparation rejects a dirty worktree by default. To deliberately run the exact
current working files, including uncommitted changes, use:

```bash
.venv-analysis/bin/python scripts/vista_pipeline.py prepare --allow-dirty
```

The dirty file list and hashes of all synchronized measurement sources are
recorded in the immutable run specification. This option does not make an
uncommitted run appear to correspond to a clean Git revision.

Preparation may request the TACC password and MFA token once while establishing
the reusable SSH connection. All later SSH and rsync operations use that same
connection. The generated run ID has UTC form `YYYYMMDDTHHMMSSZ`.

The published image must have a SHA-256 sidecar at `<image>.sha256`. If it is
missing, preparation moves to `WAITING_FOR_IMAGE_DIGEST` and prints one exact
`sbatch` command for a 20-minute, non-GPU `gg` checksum job. Review and submit
that command yourself. After it completes, continue the same run with:

```bash
.venv-analysis/bin/python scripts/vista_pipeline.py resume --run <run-id>
```

The checksum job writes the sidecar atomically and never overwrites an existing
one. Preparation reads only the small sidecar on the login node. The generated
pilot job independently hashes the full image and checks that digest on its
allocated compute node before the runtime contract or measurements begin. If
the digest is already known from a trusted build record, it may be supplied
with `--image-sha256` instead.

Preparation ends at:

```text
gate: AWAITING_USER_SUBMISSION
next manual command:
ssh ... ravitejg@vista.tacc.utexas.edu 'cd ... && sbatch --parsable .vista_pipeline/job.slurm'
```

Review and execute that printed command yourself. This is the only operation
that submits GPU work.

Then start the supervisor using the run ID printed by `prepare`:

```bash
.venv-analysis/bin/python scripts/vista_pipeline.py watch --run <run-id>
```

The supervisor discovers the uniquely named job, verifies its owner, working
directory, job name, and submitted script, then monitors it every 120 seconds.
If automatic discovery is ambiguous, attach the ID returned by `sbatch`:

```bash
.venv-analysis/bin/python scripts/vista_pipeline.py watch \
  --run <run-id> \
  --job-id <slurm-job-id>
```

## Status And Recovery

Status is local and does not require a working Vista connection:

```bash
.venv-analysis/bin/python scripts/vista_pipeline.py status --run <run-id>
```

If the Mac sleeps, its network changes, or the SSH master expires, the run moves
to `WAITING_FOR_AUTH`. Resume it with:

```bash
.venv-analysis/bin/python scripts/vista_pipeline.py resume --run <run-id>
```

This requests MFA once, re-establishes the master, and continues from the safe
gate. It does not submit or resubmit a job.

For a single nonblocking monitoring check, use:

```bash
.venv-analysis/bin/python scripts/vista_pipeline.py watch \
  --run <run-id> \
  --once
```

## Failure Behavior

- `FAILED_ENVIRONMENT`: local validation, image, source staging, or remote hash
  validation failed before submission.
- `WAITING_FOR_IMAGE_DIGEST`: a prepared, user-submitted non-GPU checksum job
  must create the image sidecar before pilot preparation can continue.
- `FAILED_JOB`: Slurm reported a failed terminal state. Bounded stdout/stderr
  excerpts are saved in the run's local `diagnostics.json`.
- `FAILED_ARTIFACTS`: required output, transfer, inventory, or checksum
  validation failed.
- `FAILED_INVARIANT`: the GPU-side scientific validation did not pass.
- `FAILED_ANALYSIS`: raw data passed validation, but local derived outputs did
  not complete.

A failed GPU run is never resubmitted. Diagnose it and prepare a fresh run ID
after the correction. Vista raw artifacts remain in place.

## Current Scope

This first implementation supports the Headroom 2 extension pilot only. A real
Vista smoke test and successful pilot are required before extending the
automation to full runs or other studies.
