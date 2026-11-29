#!/usr/bin/env python3
"""Correctness-gated local orchestrator for Vista Headroom 2 extension pilots."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterator, Sequence


REMOTE_USER = "ravitejg"
REMOTE_HOST = "vista.tacc.utexas.edu"
REMOTE_TARGET = f"{REMOTE_USER}@{REMOTE_HOST}"
STUDY_NAME = "headroom_2_extension"
RESULT_SUFFIX = f"__{STUDY_NAME}_pilot"
DEFAULT_IMAGE_RELATIVE = "containers/kv-cache-research_vista-cu128.sif"
DEFAULT_PARTITION = "gh"
DEFAULT_WALLTIME = "01:00:00"
ACTIVE_SLURM_STATES = {
    "CONFIGURING",
    "COMPLETING",
    "PENDING",
    "REQUEUED",
    "RESIZING",
    "RUNNING",
    "SUSPENDED",
}
QUEUED_SLURM_STATES = ACTIVE_SLURM_STATES - {"RUNNING", "COMPLETING"}
RUN_ID_PATTERN = re.compile(r"^\d{8}T\d{6}Z$")
JOB_ID_PATTERN = re.compile(r"^\d+(?:_[0-9]+)?$")


class PipelineError(RuntimeError):
    """A fail-closed workflow error."""


class AuthenticationRequired(PipelineError):
    """The reusable SSH session is not available."""


class ImageDigestRequired(PipelineError):
    """A user-submitted checksum job must finish before preparation can continue."""


def utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def default_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def run_command(
    args: Sequence[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    capture_output: bool = True,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        list(args),
        cwd=cwd,
        env=env,
        text=True,
        capture_output=capture_output,
        check=False,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.strip() if completed.stderr else ""
        stdout = completed.stdout.strip() if completed.stdout else ""
        detail = stderr or stdout or f"exit status {completed.returncode}"
        raise PipelineError(f"Command failed: {shlex.join(args)}\n{detail}")
    return completed


def parse_scontrol(output: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for token in shlex.split(output):
        if "=" in token:
            key, value = token.split("=", 1)
            fields[key] = value
    return fields


def parse_sacct(output: str, job_id: str) -> tuple[str, str] | None:
    for line in output.splitlines():
        fields = [field.strip() for field in line.split("|")]
        if len(fields) >= 3 and fields[0] == job_id:
            return fields[1].split()[0].split("+")[0], fields[2]
    return None


class VistaPipeline:
    def __init__(
        self,
        repo_root: Path,
        *,
        state_root: Path | None = None,
        control_path: Path | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.python = self.repo_root / ".venv-analysis" / "bin" / "python"
        self.state_root = (
            state_root or self.repo_root / ".codex_state" / "vista_pipeline"
        )
        control_dir = Path(
            os.environ.get(
                "VISTA_SSH_CONTROL_DIR", f"/tmp/kv-cache-vista-{os.getuid()}"
            )
        )
        self.control_path = control_path or control_dir / "master"

    @property
    def ssh_batch_args(self) -> list[str]:
        return [
            "ssh",
            "-S",
            str(self.control_path),
            "-o",
            "BatchMode=yes",
            REMOTE_TARGET,
        ]

    @property
    def rsync_shell(self) -> str:
        return f"ssh -S {shlex.quote(str(self.control_path))} -o BatchMode=yes"

    def state_dir(self, run_id: str) -> Path:
        return self.state_root / "runs" / run_id

    def state_path(self, run_id: str) -> Path:
        return self.state_dir(run_id) / "state.json"

    def load_state(self, run_id: str) -> dict[str, Any]:
        path = self.state_path(run_id)
        if not path.is_file():
            raise PipelineError(f"Unknown run: {run_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    def save_state(self, state: dict[str, Any]) -> None:
        state["updated_at"] = utc_now()
        atomic_write_json(self.state_path(str(state["run_id"])), state)

    def transition(self, state: dict[str, Any], gate: str, detail: str) -> None:
        state["gate"] = gate
        state.setdefault("history", []).append(
            {"at": utc_now(), "gate": gate, "detail": detail}
        )
        self.save_state(state)

    @contextmanager
    def lock(self, run_id: str) -> Iterator[None]:
        directory = self.state_dir(run_id)
        directory.mkdir(parents=True, exist_ok=True)
        lock_path = directory / "pipeline.lock"
        with lock_path.open("a+", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise PipelineError(
                    f"Another pipeline process owns run {run_id}"
                ) from error
            yield

    def session_healthy(self) -> bool:
        completed = subprocess.run(
            ["ssh", "-S", str(self.control_path), "-O", "check", REMOTE_TARGET],
            cwd=self.repo_root,
            text=True,
            capture_output=True,
            check=False,
        )
        return completed.returncode == 0

    def ensure_session(self, *, interactive: bool) -> None:
        if self.session_healthy():
            return
        if not interactive:
            raise AuthenticationRequired(
                "Vista SSH session is unavailable; run the session command and complete MFA once"
            )
        self.control_path.parent.mkdir(parents=True, exist_ok=True)
        self.control_path.parent.chmod(0o700)
        completed = subprocess.run(
            [
                "ssh",
                "-M",
                "-S",
                str(self.control_path),
                "-o",
                "ControlPersist=8h",
                "-o",
                "ServerAliveInterval=60",
                "-o",
                "ServerAliveCountMax=3",
                "-Nf",
                REMOTE_TARGET,
            ],
            cwd=self.repo_root,
            check=False,
        )
        if completed.returncode != 0 or not self.session_healthy():
            raise AuthenticationRequired(
                "Could not establish the reusable Vista SSH session"
            )

    def remote(self, command: str) -> str:
        if not self.session_healthy():
            raise AuthenticationRequired(
                "Vista SSH session expired; authenticate once and resume this run"
            )
        try:
            completed = run_command([*self.ssh_batch_args, command], cwd=self.repo_root)
        except PipelineError as error:
            if not self.session_healthy():
                raise AuthenticationRequired(
                    "Vista SSH session expired; authenticate once and resume this run"
                ) from error
            raise
        return completed.stdout

    def resolve_scratch(self) -> str:
        output = self.remote('bash -l -c \'printf "__SCRATCH__=%s\\n" "$SCRATCH"\'')
        values = [
            line.removeprefix("__SCRATCH__=")
            for line in output.splitlines()
            if line.startswith("__SCRATCH__=")
        ]
        if len(values) != 1 or not values[0].startswith("/scratch/"):
            raise PipelineError("Vista returned an invalid SCRATCH path")
        self._validate_remote_path(values[0])
        return values[0]

    @staticmethod
    def _validate_remote_path(path: str) -> None:
        if not path.startswith("/") or "'" in path or "\n" in path:
            raise PipelineError(f"Unsafe remote path: {path!r}")

    def _source_files(self) -> list[Path]:
        files: list[Path] = []
        benchmark_root = self.repo_root / "benchmarking"
        for path in benchmark_root.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(self.repo_root)
            if "__pycache__" in relative.parts or path.suffix in {".pyc", ".pyo"}:
                continue
            files.append(path)
        required = (
            self.repo_root / "containers" / "vista_headroom_2_extension.slurm",
            self.repo_root
            / "scripts"
            / "execute_headroom_2_extension_on_allocated_vista.sh",
        )
        for path in required:
            if not path.is_file():
                raise PipelineError(f"Required source file is missing: {path}")
            files.append(path)
        return sorted(set(files))

    def write_source_manifest(self, run_id: str) -> tuple[Path, str]:
        lines = []
        for path in self._source_files():
            relative = path.relative_to(self.repo_root).as_posix()
            if "\n" in relative or "\\" in relative:
                raise PipelineError(f"Unsupported source filename: {relative!r}")
            lines.append(f"{sha256_file(path)}  {relative}\n")
        manifest = self.state_dir(run_id) / "source_manifest.sha256"
        manifest.write_text("".join(lines), encoding="utf-8")
        return manifest, sha256_file(manifest)

    def validate_local(self, *, allow_dirty: bool) -> dict[str, Any]:
        if not self.python.is_file():
            raise PipelineError(
                f"Required analysis environment is missing: {self.python}"
            )
        status = run_command(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=self.repo_root,
        ).stdout.splitlines()
        if status and not allow_dirty:
            raise PipelineError(
                "The worktree is dirty. Commit the intended source or rerun with --allow-dirty "
                "to record and hash the exact synchronized files."
            )
        commit = run_command(
            ["git", "rev-parse", "HEAD"], cwd=self.repo_root
        ).stdout.strip()
        run_command(
            [
                str(self.python),
                "-m",
                "unittest",
                "benchmarking.runners.test_run_headroom_2_extension",
                "benchmarking.analysis_scripts.test_analyze_headroom_2_extension",
                "benchmarking.setup.test_finalize_headroom_results",
            ],
            cwd=self.repo_root,
        )
        run_command(
            [
                "bash",
                "-n",
                "scripts/execute_headroom_2_extension_on_allocated_vista.sh",
                "benchmarking/setup/sync_to_vista.sh",
            ],
            cwd=self.repo_root,
        )
        return {
            "git_commit": commit,
            "git_status": status,
            "dirty_source": bool(status),
        }

    def _job_name(self, run_id: str) -> str:
        return f"h2x-{run_id.removesuffix('Z').replace('T', '')}"

    def _render_job(self, spec: dict[str, Any]) -> str:
        remote_repo = str(spec["remote_repo"])
        scratch = str(spec["remote_scratch"])
        image = str(spec["image"])
        run_id = str(spec["run_id"])
        container_spec = str(spec["container_run_spec"])
        job_name = str(spec["job_name"])
        log_dir = f"{remote_repo}/.vista_pipeline"
        return f"""#!/usr/bin/env bash
#SBATCH -J {job_name}
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p {spec['partition']}
#SBATCH -t {spec['walltime']}
#SBATCH -o {log_dir}/%x-%j.out
#SBATCH -e {log_dir}/%x-%j.err

set -euo pipefail

REPO_ROOT={shlex.quote(remote_repo)}
IMAGE={shlex.quote(image)}
IMAGE_SHA256={shlex.quote(str(spec['image_sha256']))}
RUN_ID={shlex.quote(run_id)}
REMOTE_SCRATCH={shlex.quote(scratch)}
PIPELINE_RUN_SPEC={shlex.quote(container_spec)}

test -d "$REPO_ROOT"
test -f "$IMAGE"
test -f "$REPO_ROOT/.vista_pipeline/run_spec.json"
printf '%s  %s\n' "$IMAGE_SHA256" "$IMAGE" | sha256sum -c -

set +u
module load tacc-apptainer
set -u
mkdir -p "$REMOTE_SCRATCH/hf_home" "$REMOTE_SCRATCH/headroom_results"
cd "$REPO_ROOT"

apptainer exec --nv \
  --bind "$REPO_ROOT:/workspace" \
  --bind "$REMOTE_SCRATCH:/scratch" \
  --env PYTHONPATH=/workspace \
  --env HF_HOME=/scratch/hf_home \
  --env TRANSFORMERS_CACHE=/scratch/hf_home/transformers \
  --env HF_DATASETS_CACHE=/scratch/hf_home/datasets \
  --env RUN_ID="$RUN_ID" \
  --env PIPELINE_RUN_SPEC="$PIPELINE_RUN_SPEC" \
  "$IMAGE" \
  bash -lc 'cd /workspace && MODE=pilot WORKSPACE_ROOT=/workspace OUTPUT_BASE=/scratch/headroom_results bash scripts/execute_headroom_2_extension_on_allocated_vista.sh'
"""

    def _upload_file(self, local_path: Path, remote_path: str) -> None:
        self._validate_remote_path(remote_path)
        run_command(
            [
                "rsync",
                "-avh",
                "-e",
                self.rsync_shell,
                str(local_path),
                f"{REMOTE_TARGET}:{remote_path}",
            ],
            cwd=self.repo_root,
        )

    def _sync_and_verify(self, state: dict[str, Any]) -> None:
        remote_repo = str(state["remote_repo"])
        sync_env = {
            **os.environ,
            "VISTA_SSH_CONTROL_DIR": str(self.control_path.parent),
            "VISTA_SSH_CONTROL_PATH": str(self.control_path),
        }
        run_command(
            [
                "bash",
                "benchmarking/setup/sync_to_vista.sh",
                REMOTE_USER,
                remote_repo,
            ],
            cwd=self.repo_root,
            env=sync_env,
        )
        remote_pipeline_dir = f"{remote_repo}/.vista_pipeline"
        self.remote(f"mkdir -p -- {shlex.quote(remote_pipeline_dir)}")
        self._upload_file(
            self.state_dir(str(state["run_id"])) / "source_manifest.sha256",
            f"{remote_pipeline_dir}/source_manifest.sha256",
        )
        self._upload_file(
            self.state_dir(str(state["run_id"])) / "run_spec.json",
            f"{remote_pipeline_dir}/run_spec.json",
        )
        self._upload_file(
            self.state_dir(str(state["run_id"])) / "job.slurm",
            f"{remote_pipeline_dir}/job.slurm",
        )
        verify_command = (
            f"cd {shlex.quote(remote_repo)} && "
            f"printf '%s  %s\\n%s  %s\\n' "
            f"{shlex.quote(str(state['run_spec_sha256']))} .vista_pipeline/run_spec.json "
            f"{shlex.quote(str(state['job_script_sha256']))} .vista_pipeline/job.slurm "
            "| sha256sum -c - && "
            "sha256sum -c .vista_pipeline/source_manifest.sha256 && "
            "bash -n .vista_pipeline/job.slurm"
        )
        self.remote(verify_command)

    def submission_command(self, state: dict[str, Any]) -> str:
        remote_repo = str(state["remote_repo"])
        remote_command = (
            f"cd {shlex.quote(remote_repo)} && "
            "sbatch --parsable .vista_pipeline/job.slurm"
        )
        return shlex.join(
            [
                "ssh",
                "-S",
                str(self.control_path),
                "-o",
                "BatchMode=yes",
                REMOTE_TARGET,
                remote_command,
            ]
        )

    def _stage_image_digest_job(self, state: dict[str, Any]) -> None:
        run_id = str(state["run_id"])
        image = str(state["image"])
        sidecar = image + ".sha256"
        job_name = f"imgsha-{run_id.removesuffix('Z').replace('T', '')}"
        remote_dir = (
            f"{state['remote_scratch']}/kv_cache_pipeline/image_digest_jobs/{run_id}"
        )
        job = f"""#!/usr/bin/env bash
#SBATCH -J {job_name}
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gg
#SBATCH -t 00:20:00
#SBATCH -o {remote_dir}/%x-%j.out
#SBATCH -e {remote_dir}/%x-%j.err

set -euo pipefail

IMAGE={shlex.quote(image)}
SIDECAR={shlex.quote(sidecar)}
test -f "$IMAGE"
if [[ -e "$SIDECAR" ]]; then
  echo "Digest sidecar already exists; leaving it unchanged: $SIDECAR"
  exit 0
fi
TEMP_SIDECAR="${{SIDECAR}}.tmp.${{SLURM_JOB_ID}}"
trap 'rm -f -- "$TEMP_SIDECAR"' EXIT
sha256sum "$IMAGE" > "$TEMP_SIDECAR"
ln -- "$TEMP_SIDECAR" "$SIDECAR"
rm -f -- "$TEMP_SIDECAR"
trap - EXIT
echo "Created image digest sidecar: $SIDECAR"
"""
        local_job = self.state_dir(run_id) / "image_digest.slurm"
        local_job.write_text(job, encoding="utf-8")
        run_command(["bash", "-n", str(local_job)], cwd=self.repo_root)
        self.remote(f"mkdir -p -- {shlex.quote(remote_dir)}")
        remote_job = f"{remote_dir}/image_digest.slurm"
        self._upload_file(local_job, remote_job)
        self.remote(
            f"printf '%s  %s\\n' {shlex.quote(sha256_file(local_job))} image_digest.slurm "
            f"| (cd {shlex.quote(remote_dir)} && sha256sum -c - && bash -n image_digest.slurm)"
        )
        remote_command = (
            f"cd {shlex.quote(remote_dir)} && sbatch --parsable image_digest.slurm"
        )
        state["image_digest_submission_command"] = shlex.join(
            [
                "ssh",
                "-S",
                str(self.control_path),
                "-o",
                "BatchMode=yes",
                REMOTE_TARGET,
                remote_command,
            ]
        )
        state["image_digest_job_name"] = job_name
        state["image_digest_remote_dir"] = remote_dir
        self.transition(
            state,
            "WAITING_FOR_IMAGE_DIGEST",
            "user must manually submit the prepared non-GPU image checksum job",
        )

    def _resolve_image_digest(self, state: dict[str, Any]) -> None:
        requested_digest = state.get("requested_image_sha256")
        if requested_digest:
            image_sha256 = str(requested_digest).lower()
        else:
            sidecar = str(state["image"]) + ".sha256"
            digest_output = self.remote(
                f"if test -f {shlex.quote(sidecar)}; then "
                f"awk 'NR == 1 {{print $1}}' {shlex.quote(sidecar)}; "
                "else printf '__MISSING__\\n'; fi"
            ).strip()
            if digest_output == "__MISSING__":
                if not state.get("image_digest_submission_command"):
                    self._stage_image_digest_job(state)
                else:
                    self.transition(
                        state,
                        "WAITING_FOR_IMAGE_DIGEST",
                        "image checksum job has not produced the sidecar yet",
                    )
                raise ImageDigestRequired(
                    "Submit the prepared image checksum job, then resume this run"
                )
            image_sha256 = digest_output.lower()
        if not re.fullmatch(r"[0-9a-f]{64}", image_sha256):
            raise PipelineError(
                "Container image SHA-256 must contain exactly 64 hex digits"
            )
        state["image_sha256"] = image_sha256
        self.save_state(state)

    def _write_run_files(self, state: dict[str, Any]) -> None:
        run_id = str(state["run_id"])
        run_spec = {
            key: state[key]
            for key in (
                "schema_version",
                "run_id",
                "study",
                "mode",
                "created_at",
                "git_commit",
                "git_status",
                "dirty_source",
                "source_manifest_sha256",
                "remote_scratch",
                "remote_repo",
                "remote_result",
                "image",
                "image_sha256",
                "container_run_spec",
                "job_name",
                "partition",
                "walltime",
            )
        }
        atomic_write_json(self.state_dir(run_id) / "run_spec.json", run_spec)
        job_path = self.state_dir(run_id) / "job.slurm"
        job_path.write_text(self._render_job(run_spec), encoding="utf-8")
        run_command(["bash", "-n", str(job_path)], cwd=self.repo_root)
        state["run_spec_sha256"] = sha256_file(self.state_dir(run_id) / "run_spec.json")
        state["job_script_sha256"] = sha256_file(job_path)
        self.save_state(state)

    def _initialize_remote_paths(self, state: dict[str, Any]) -> None:
        run_id = str(state["run_id"])
        scratch = self.resolve_scratch()
        remote_repo = f"{scratch}/kv_cache_pipeline/sources/{run_id}"
        remote_result = f"{scratch}/headroom_results/{run_id}{RESULT_SUFFIX}"
        image = f"{scratch}/{state['image_relative']}"
        for path in (remote_repo, remote_result, image):
            self._validate_remote_path(path)
        if (
            self.remote(f"test -e {shlex.quote(remote_repo)}; printf '%s' $?").strip()
            == "0"
        ):
            raise PipelineError(f"Remote staged source already exists: {remote_repo}")
        if (
            self.remote(f"test -e {shlex.quote(remote_result)}; printf '%s' $?").strip()
            == "0"
        ):
            raise PipelineError(
                f"Remote result directory already exists: {remote_result}"
            )
        self.remote(f"test -f {shlex.quote(image)}")
        local_result = (
            self.repo_root / "experiments" / "results" / f"{run_id}{RESULT_SUFFIX}"
        )
        if local_result.exists():
            raise PipelineError(
                f"Local result directory already exists: {local_result}"
            )

        container_run_spec = (
            f"/scratch{remote_repo.removeprefix(scratch)}/.vista_pipeline/run_spec.json"
        )
        state.update(
            {
                "remote_scratch": scratch,
                "remote_repo": remote_repo,
                "remote_result": remote_result,
                "local_result": str(local_result),
                "image": image,
                "container_run_spec": container_run_spec,
                "job_name": self._job_name(run_id),
            }
        )
        self.save_state(state)

    def _complete_prepare(self, state: dict[str, Any]) -> dict[str, Any]:
        if not state.get("remote_repo"):
            self._initialize_remote_paths(state)
        if not state.get("image_sha256"):
            self._resolve_image_digest(state)
        self.remote(f"mkdir -p -- {shlex.quote(str(state['remote_repo']))}")
        run_id = str(state["run_id"])
        if (
            not (self.state_dir(run_id) / "run_spec.json").is_file()
            or not (self.state_dir(run_id) / "job.slurm").is_file()
            or not state.get("run_spec_sha256")
            or not state.get("job_script_sha256")
        ):
            self._write_run_files(state)
        self._sync_and_verify(state)
        self.transition(
            state, "SYNCED", "source staged through the reusable SSH session"
        )
        self.transition(
            state, "REMOTE_VALIDATED", "remote source hashes and job syntax passed"
        )
        state["submission_command"] = self.submission_command(state)
        self.transition(
            state,
            "AWAITING_USER_SUBMISSION",
            "user must manually execute the generated sbatch command",
        )
        return state

    def prepare(
        self,
        *,
        run_id: str,
        allow_dirty: bool,
        image_relative: str,
        partition: str,
        walltime: str,
        image_sha256: str | None = None,
    ) -> dict[str, Any]:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            raise PipelineError("Run ID must use UTC format YYYYMMDDTHHMMSSZ")
        if self.state_path(run_id).exists():
            raise PipelineError(
                f"Run {run_id} already exists; use resume or choose a new run ID"
            )
        if image_relative.startswith("/") or ".." in Path(image_relative).parts:
            raise PipelineError("Image must be a safe path relative to Vista SCRATCH")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", partition):
            raise PipelineError("Unsafe Slurm partition")
        if not re.fullmatch(r"\d{2}:\d{2}:\d{2}", walltime):
            raise PipelineError("Wall time must use HH:MM:SS")

        with self.lock(run_id):
            state: dict[str, Any] = {
                "schema_version": 1,
                "run_id": run_id,
                "study": STUDY_NAME,
                "mode": "pilot",
                "gate": "DRAFT",
                "created_at": utc_now(),
                "updated_at": utc_now(),
                "history": [
                    {"at": utc_now(), "gate": "DRAFT", "detail": "run created"}
                ],
                "allow_dirty": allow_dirty,
                "image_relative": image_relative,
                "requested_image_sha256": image_sha256,
                "partition": partition,
                "walltime": walltime,
                "control_path": str(self.control_path),
            }
            self.save_state(state)
            try:
                state.update(self.validate_local(allow_dirty=allow_dirty))
                manifest, manifest_digest = self.write_source_manifest(run_id)
                state["source_manifest"] = str(manifest)
                state["source_manifest_sha256"] = manifest_digest
                self.transition(
                    state, "LOCAL_VALIDATED", "targeted tests and source capture passed"
                )

                self.ensure_session(interactive=True)
                self.transition(state, "AUTHENTICATED", "reusable SSH master verified")
                return self._complete_prepare(state)
            except ImageDigestRequired:
                return state
            except AuthenticationRequired:
                state["resume_gate"] = state["gate"]
                self.transition(state, "WAITING_FOR_AUTH", "SSH master is unavailable")
                raise
            except Exception as error:
                self.transition(state, "FAILED_ENVIRONMENT", str(error).splitlines()[0])
                raise

    def _discover_job_id(self, state: dict[str, Any]) -> str | None:
        name = shlex.quote(str(state["job_name"]))
        output = self.remote(f"squeue -h -u {REMOTE_USER} -n {name} -o '%i|%T|%j|%Z'")
        matches = []
        for line in output.splitlines():
            fields = line.strip().split("|")
            if len(fields) >= 4 and fields[2] == state["job_name"]:
                matches.append(fields[0])
        if len(matches) > 1:
            raise PipelineError(f"Multiple active Slurm jobs match {state['job_name']}")
        if matches:
            return matches[0]
        run_date = str(state["run_id"])[0:8]
        start_date = f"{run_date[0:4]}-{run_date[4:6]}-{run_date[6:8]}"
        accounting = self.remote(
            f"sacct -X -n --name={name} --starttime {start_date} "
            "--format=JobIDRaw,State,JobName -P"
        )
        historical = []
        for line in accounting.splitlines():
            fields = [field.strip() for field in line.split("|")]
            if (
                len(fields) >= 3
                and fields[2] == state["job_name"]
                and JOB_ID_PATTERN.fullmatch(fields[0])
            ):
                historical.append(fields[0])
        historical = sorted(set(historical))
        if len(historical) > 1:
            raise PipelineError(
                f"Multiple Slurm jobs match {state['job_name']}; pass --job-id explicitly"
            )
        return historical[0] if historical else None

    def attach_job(self, state: dict[str, Any], job_id: str) -> None:
        if not JOB_ID_PATTERN.fullmatch(job_id):
            raise PipelineError("Invalid Slurm job ID")
        output = self.remote(f"scontrol show job -o {shlex.quote(job_id)}")
        fields = parse_scontrol(output)
        expected_command = f"{state['remote_repo']}/.vista_pipeline/job.slurm"
        failures = []
        if fields.get("JobName") != state["job_name"]:
            failures.append("job name")
        if not fields.get("UserId", "").startswith(f"{REMOTE_USER}("):
            failures.append("job owner")
        if fields.get("WorkDir") != state["remote_repo"]:
            failures.append("working directory")
        reported_command = fields.get("Command", "")
        if reported_command and not reported_command.startswith("/"):
            reported_command = str(
                PurePosixPath(fields.get("WorkDir", "")) / reported_command
            )
        if reported_command != expected_command:
            failures.append("submitted script")
        if failures:
            raise PipelineError("Refusing mismatched Slurm job: " + ", ".join(failures))
        state["job_id"] = job_id
        self.transition(state, "QUEUED", f"verified Slurm job {job_id}")

    def query_job(self, job_id: str) -> tuple[str, str]:
        output = self.remote(f"squeue -h -j {shlex.quote(job_id)} -o '%T|%i'")
        for line in output.splitlines():
            fields = line.strip().split("|")
            if len(fields) >= 2 and fields[1] == job_id:
                return fields[0].split()[0].upper(), "unknown"
        accounting = self.remote(
            f"sacct -X -n -j {shlex.quote(job_id)} --format=JobIDRaw,State,ExitCode -P"
        )
        result = parse_sacct(accounting, job_id)
        if result is None:
            raise PipelineError(f"Slurm has no status for verified job {job_id}")
        return result[0].upper(), result[1]

    def _write_diagnostics(
        self, state: dict[str, Any], slurm_state: str, exit_code: str
    ) -> Path:
        job_id = str(state["job_id"])
        log_dir = f"{state['remote_repo']}/.vista_pipeline"
        stdout_path = f"{log_dir}/{state['job_name']}-{job_id}.out"
        stderr_path = f"{log_dir}/{state['job_name']}-{job_id}.err"
        excerpts: dict[str, str] = {}
        for label, path in (("stdout_tail", stdout_path), ("stderr_tail", stderr_path)):
            try:
                excerpts[label] = self.remote(
                    f"test -f {shlex.quote(path)} && tail -n 120 -- {shlex.quote(path)} || true"
                )
            except PipelineError as error:
                excerpts[label] = f"diagnostic collection failed: {error}"
        diagnostic = {
            "run_id": state["run_id"],
            "job_id": job_id,
            "slurm_state": slurm_state,
            "exit_code": exit_code,
            "collected_at": utc_now(),
            **excerpts,
        }
        path = self.state_dir(str(state["run_id"])) / "diagnostics.json"
        atomic_write_json(path, diagnostic)
        return path

    def _retrieve_verify_analyze(self, state: dict[str, Any]) -> None:
        remote_result = str(state["remote_result"])
        required = (
            "artifact_inventory.json",
            "SHA256SUMS",
            "pilot_validation.json",
            "run_manifest.json",
            "summary.json",
        )
        checks = " && ".join(
            f"test -f {shlex.quote(remote_result + '/' + name)}" for name in required
        )
        try:
            self.remote(checks)
        except AuthenticationRequired:
            raise
        except Exception:
            self.transition(
                state,
                "FAILED_ARTIFACTS",
                "required finalized Vista artifacts are missing",
            )
            raise
        self.transition(
            state, "REMOTE_FINALIZED", "required finalized artifacts exist on Vista"
        )

        local_result = Path(str(state["local_result"]))
        local_parent = local_result.parent
        local_parent.mkdir(parents=True, exist_ok=True)
        if local_result.exists() and not state.get("retrieval_started"):
            raise PipelineError(
                f"Refusing to merge into existing local result: {local_result}"
            )
        state["retrieval_started"] = True
        self.save_state(state)
        rsync_args = [
            "rsync",
            "-avh",
            "--progress",
            "-e",
            self.rsync_shell,
            f"{REMOTE_TARGET}:{remote_result}",
            f"{local_parent}/",
        ]
        last_error: PipelineError | None = None
        for attempt in range(3):
            if not self.session_healthy():
                raise AuthenticationRequired(
                    "Vista SSH session expired during artifact retrieval"
                )
            try:
                run_command(rsync_args, cwd=self.repo_root)
                last_error = None
                break
            except PipelineError as error:
                last_error = error
                if not self.session_healthy():
                    raise AuthenticationRequired(
                        "Vista SSH session expired during artifact retrieval"
                    ) from error
                if attempt < 2:
                    time.sleep(2**attempt)
        if last_error is not None:
            self.transition(
                state,
                "FAILED_ARTIFACTS",
                "artifact transfer failed after three attempts",
            )
            raise last_error
        if not local_result.is_dir():
            self.transition(
                state,
                "FAILED_ARTIFACTS",
                "rsync did not create the expected local directory",
            )
            raise PipelineError(
                f"Rsync did not create the expected result directory: {local_result}"
            )
        self.transition(
            state, "RETRIEVED", "complete remote run directory copied to the Mac"
        )

        try:
            run_command(
                [
                    str(self.python),
                    "benchmarking/setup/finalize_headroom_results.py",
                    str(local_result),
                    "--verify",
                ],
                cwd=self.repo_root,
            )
        except Exception:
            self.transition(
                state,
                "FAILED_ARTIFACTS",
                "local inventory or checksum verification failed",
            )
            raise
        self.transition(
            state, "LOCALLY_VERIFIED", "artifact inventory and hashes match"
        )
        validation_path = local_result / "pilot_validation.json"
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        if validation.get("passed") is not True:
            self.transition(
                state, "FAILED_INVARIANT", "pilot_validation.json did not pass"
            )
            raise PipelineError(
                "Measurement invariants failed; analysis and promotion are blocked"
            )
        self.transition(
            state, "INVARIANTS_PASSED", "pilot validation reports passed=true"
        )

        analysis_dir = local_result / "analysis"
        if analysis_dir.exists():
            shutil.rmtree(analysis_dir)
        try:
            run_command(
                [
                    str(self.python),
                    "benchmarking/analysis_scripts/analyze_headroom_2_extension.py",
                    "--run-dir",
                    str(local_result),
                    "--output-dir",
                    str(analysis_dir),
                ],
                cwd=self.repo_root,
            )
        except Exception:
            if analysis_dir.exists():
                shutil.rmtree(analysis_dir)
            self.transition(
                state,
                "FAILED_ANALYSIS",
                "local analysis failed; partial outputs removed",
            )
            raise
        expected_analysis = (
            "compute_h2d_vs_k.csv",
            "mfu_prefetch_policy_table.csv",
            "compute_and_h2d_time_vs_k.png",
            "overlap_feasibility_vs_k.png",
            "prefetch_limits.json",
        )
        missing_analysis = [
            name for name in expected_analysis if not (analysis_dir / name).is_file()
        ]
        if missing_analysis:
            if analysis_dir.exists():
                shutil.rmtree(analysis_dir)
            self.transition(
                state,
                "FAILED_ANALYSIS",
                "analysis command omitted required outputs: "
                + ", ".join(missing_analysis),
            )
            raise PipelineError("Local analysis completed without all required outputs")
        self.transition(state, "ANALYZED", "verified raw artifacts analyzed locally")
        self.transition(
            state,
            "COMPLETE",
            "pilot workflow completed; promotion still requires review",
        )

    def watch(
        self,
        *,
        run_id: str,
        job_id: str | None,
        poll_seconds: int,
        once: bool,
    ) -> dict[str, Any]:
        if poll_seconds < 5:
            raise PipelineError("Polling interval must be at least 5 seconds")
        with self.lock(run_id):
            state = self.load_state(run_id)
            try:
                self.ensure_session(interactive=False)
                if not state.get("job_id"):
                    discovered = job_id or self._discover_job_id(state)
                    if not discovered:
                        self.transition(
                            state,
                            "WAITING_FOR_SUBMISSION",
                            "no matching user-submitted Slurm job is visible",
                        )
                        return state
                    self.attach_job(state, discovered)
                elif job_id and job_id != state["job_id"]:
                    raise PipelineError(
                        f"Run is already attached to Slurm job {state['job_id']}"
                    )

                while True:
                    slurm_state, exit_code = self.query_job(str(state["job_id"]))
                    state["slurm_state"] = slurm_state
                    state["slurm_exit_code"] = exit_code
                    if slurm_state == "RUNNING" and state["gate"] != "RUNNING":
                        self.transition(
                            state, "RUNNING", f"Slurm job {state['job_id']} is running"
                        )
                    elif (
                        slurm_state in QUEUED_SLURM_STATES and state["gate"] != "QUEUED"
                    ):
                        self.transition(
                            state, "QUEUED", f"Slurm state is {slurm_state}"
                        )
                    else:
                        self.save_state(state)

                    if slurm_state in ACTIVE_SLURM_STATES:
                        if once:
                            return state
                        time.sleep(poll_seconds)
                        continue
                    if slurm_state != "COMPLETED" or exit_code not in {
                        "0:0",
                        "unknown",
                    }:
                        diagnostic = self._write_diagnostics(
                            state, slurm_state, exit_code
                        )
                        self.transition(
                            state,
                            "FAILED_JOB",
                            f"Slurm state={slurm_state} exit={exit_code}; diagnostics={diagnostic}",
                        )
                        raise PipelineError(
                            f"Vista job failed ({slurm_state}, {exit_code}); see {diagnostic}"
                        )
                    self._retrieve_verify_analyze(state)
                    return state
            except AuthenticationRequired:
                state["resume_gate"] = state["gate"]
                self.transition(state, "WAITING_FOR_AUTH", "SSH master is unavailable")
                raise

    def resume(self, run_id: str, *, poll_seconds: int, once: bool) -> dict[str, Any]:
        state = self.load_state(run_id)
        if state["gate"] == "COMPLETE":
            return state
        legacy_digest_failure = (
            state["gate"] == "FAILED_ENVIRONMENT"
            and state.get("history")
            and "Container digest sidecar is missing"
            in str(state["history"][-1].get("detail", ""))
        )
        if legacy_digest_failure:
            with self.lock(run_id):
                state = self.load_state(run_id)
                state.update(
                    self.validate_local(allow_dirty=bool(state.get("allow_dirty")))
                )
                manifest, manifest_digest = self.write_source_manifest(run_id)
                state["source_manifest"] = str(manifest)
                state["source_manifest_sha256"] = manifest_digest
                self.transition(
                    state,
                    "LOCAL_VALIDATED",
                    "pre-submission source snapshot refreshed after pipeline correction",
                )
                self.ensure_session(interactive=True)
                self.transition(state, "AUTHENTICATED", "reusable SSH master verified")
                try:
                    return self._complete_prepare(state)
                except ImageDigestRequired:
                    return state
        if state["gate"] == "WAITING_FOR_IMAGE_DIGEST":
            self.ensure_session(interactive=True)
            with self.lock(run_id):
                state = self.load_state(run_id)
                self.transition(state, "AUTHENTICATED", "reusable SSH master verified")
                try:
                    return self._complete_prepare(state)
                except ImageDigestRequired:
                    return state
        if state["gate"] == "WAITING_FOR_AUTH":
            self.ensure_session(interactive=True)
            resume_gate = state.get("resume_gate")
            if resume_gate in {
                "LOCAL_VALIDATED",
                "AUTHENTICATED",
                "SYNCED",
                "REMOTE_VALIDATED",
            }:
                with self.lock(run_id):
                    state = self.load_state(run_id)
                    self.transition(
                        state, "AUTHENTICATED", "reusable SSH master re-established"
                    )
                    try:
                        return self._complete_prepare(state)
                    except AuthenticationRequired:
                        state["resume_gate"] = state["gate"]
                        self.transition(
                            state, "WAITING_FOR_AUTH", "SSH master is unavailable"
                        )
                        raise
        if state["gate"] in {
            "AWAITING_USER_SUBMISSION",
            "WAITING_FOR_SUBMISSION",
            "QUEUED",
            "RUNNING",
            "REMOTE_FINALIZED",
            "RETRIEVED",
            "LOCALLY_VERIFIED",
            "INVARIANTS_PASSED",
            "WAITING_FOR_AUTH",
        } and state.get("remote_repo"):
            return self.watch(
                run_id=run_id,
                job_id=None,
                poll_seconds=poll_seconds,
                once=once,
            )
        raise PipelineError(
            f"Run {run_id} stopped at {state['gate']}; inspect status/diagnostics and use a new run ID for a rerun"
        )

    def print_status(self, state: dict[str, Any]) -> None:
        print(f"run: {state['run_id']}")
        print(f"gate: {state['gate']}")
        if state.get("job_id"):
            print(f"job: {state['job_id']} ({state.get('slurm_state', 'attached')})")
        print(
            f"auth: {'master healthy' if self.session_healthy() else 'authentication required'}"
        )
        if state.get("history"):
            print(f"last update: {state['history'][-1]['detail']}")
        if state["gate"] == "WAITING_FOR_IMAGE_DIGEST":
            print("next manual command (non-GPU checksum job):")
            print(state["image_digest_submission_command"])
        if state["gate"] in {"AWAITING_USER_SUBMISSION", "WAITING_FOR_SUBMISSION"}:
            print("next manual command:")
            print(state["submission_command"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automate a correctness-gated Vista Headroom 2 extension pilot"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "session", help="establish or verify the reusable Vista SSH session"
    )

    prepare = subparsers.add_parser(
        "prepare", help="validate, stage, and prepare a pilot"
    )
    prepare.add_argument("--run-id", default=default_run_id())
    prepare.add_argument("--allow-dirty", action="store_true")
    prepare.add_argument("--image-relative", default=DEFAULT_IMAGE_RELATIVE)
    prepare.add_argument(
        "--image-sha256",
        help="expected image digest; defaults to reading <image>.sha256 on Vista",
    )
    prepare.add_argument("--partition", default=DEFAULT_PARTITION)
    prepare.add_argument("--walltime", default=DEFAULT_WALLTIME)

    status = subparsers.add_parser("status", help="show durable local run status")
    status.add_argument("--run", required=True)

    watch = subparsers.add_parser(
        "watch", help="attach to and monitor a manually submitted job"
    )
    watch.add_argument("--run", required=True)
    watch.add_argument("--job-id")
    watch.add_argument("--poll-seconds", type=int, default=120)
    watch.add_argument("--once", action="store_true")

    resume = subparsers.add_parser(
        "resume", help="resume monitoring after reauthentication"
    )
    resume.add_argument("--run", required=True)
    resume.add_argument("--poll-seconds", type=int, default=120)
    resume.add_argument("--once", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]
    pipeline = VistaPipeline(repo_root)
    try:
        if args.command == "session":
            pipeline.ensure_session(interactive=True)
            print(f"Reusable Vista SSH session is healthy: {pipeline.control_path}")
            return 0
        if args.command == "prepare":
            state = pipeline.prepare(
                run_id=args.run_id,
                allow_dirty=args.allow_dirty,
                image_relative=args.image_relative,
                partition=args.partition,
                walltime=args.walltime,
                image_sha256=args.image_sha256,
            )
            pipeline.print_status(state)
            if state["gate"] == "WAITING_FOR_IMAGE_DIGEST":
                print("After the checksum job completes, run:")
                print(
                    f"{pipeline.python} scripts/vista_pipeline.py resume --run {state['run_id']}"
                )
            else:
                print("After manually submitting the pilot, run:")
                print(
                    f"{pipeline.python} scripts/vista_pipeline.py watch --run {state['run_id']}"
                )
            return 0
        if args.command == "status":
            pipeline.print_status(pipeline.load_state(args.run))
            return 0
        if args.command == "watch":
            state = pipeline.watch(
                run_id=args.run,
                job_id=args.job_id,
                poll_seconds=args.poll_seconds,
                once=args.once,
            )
            pipeline.print_status(state)
            return 0
        if args.command == "resume":
            state = pipeline.resume(
                args.run, poll_seconds=args.poll_seconds, once=args.once
            )
            pipeline.print_status(state)
            return 0
    except AuthenticationRequired as error:
        print(f"Authentication required: {error}", file=sys.stderr)
        return 3
    except PipelineError as error:
        print(f"Pipeline stopped: {error}", file=sys.stderr)
        return 2
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
