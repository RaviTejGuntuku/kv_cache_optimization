from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from benchmarking.setup.vista_pipeline import (
    AuthenticationRequired,
    PipelineError,
    VistaPipeline,
    parse_sacct,
    parse_scontrol,
)


RUN_ID = "20260925T120000Z"


class FakePipeline(VistaPipeline):
    def __init__(self, root: Path) -> None:
        super().__init__(
            root,
            state_root=root / "state",
            control_path=root / "control" / "master",
        )
        self.remote_commands: list[str] = []
        self.synced = False
        self.fail_auth_once = False
        self.uploaded: list[tuple[Path, str]] = []

    def session_healthy(self) -> bool:
        return True

    def ensure_session(self, *, interactive: bool) -> None:
        if self.fail_auth_once:
            self.fail_auth_once = False
            raise AuthenticationRequired("simulated expiration")

    def validate_local(self, *, allow_dirty: bool) -> dict[str, object]:
        return {
            "git_commit": "a" * 40,
            "git_status": [" M intended.py"] if allow_dirty else [],
            "dirty_source": allow_dirty,
        }

    def write_source_manifest(self, run_id: str) -> tuple[Path, str]:
        path = self.state_dir(run_id) / "source_manifest.sha256"
        path.write_text(f"{'b' * 64}  intended.py\n", encoding="utf-8")
        return path, "c" * 64

    def remote(self, command: str) -> str:
        self.remote_commands.append(command)
        if "__SCRATCH__" in command:
            return "__SCRATCH__=/scratch/11504/ravitejg\n"
        if command.startswith("test -e "):
            return "1"
        if ".sif.sha256" in command:
            return f"{'d' * 64}\n"
        return ""

    def _sync_and_verify(self, state: dict[str, object]) -> None:
        self.synced = True

    def _upload_file(self, local_path: Path, remote_path: str) -> None:
        self.uploaded.append((local_path, remote_path))


def completed(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args, 0, "", "")


class VistaPipelineTest(unittest.TestCase):
    def test_slurm_parsers(self) -> None:
        fields = parse_scontrol(
            "JobId=123 JobName=h2x UserId=ravitejg(11504) WorkDir=/scratch/run Command=/scratch/run/job.slurm"
        )
        self.assertEqual(fields["JobName"], "h2x")
        self.assertEqual(fields["Command"], "/scratch/run/job.slurm")
        self.assertEqual(
            parse_sacct("123|COMPLETED|0:0\n123.batch|COMPLETED|0:0\n", "123"),
            ("COMPLETED", "0:0"),
        )

    def test_prepare_stages_immutable_run_without_submitting(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pipeline = FakePipeline(root)
            state = pipeline.prepare(
                run_id=RUN_ID,
                allow_dirty=True,
                image_relative="containers/image.sif",
                partition="gh",
                walltime="01:00:00",
            )

            self.assertEqual(state["gate"], "AWAITING_USER_SUBMISSION")
            self.assertTrue(pipeline.synced)
            self.assertTrue(state["dirty_source"])
            self.assertFalse(
                any("sbatch" in command for command in pipeline.remote_commands)
            )
            self.assertIn(
                "sbatch --parsable .vista_pipeline/job.slurm",
                state["submission_command"],
            )
            run_spec = json.loads(
                (pipeline.state_dir(RUN_ID) / "run_spec.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(run_spec["source_manifest_sha256"], "c" * 64)
            self.assertEqual(run_spec["image_sha256"], "d" * 64)
            job = (pipeline.state_dir(RUN_ID) / "job.slurm").read_text(encoding="utf-8")
            self.assertIn(f"RUN_ID={RUN_ID}", job)
            self.assertIn("PIPELINE_RUN_SPEC=", job)
            self.assertIn("sha256sum -c -", job)
            self.assertNotIn("sbatch ", job)

    def test_authentication_pause_can_resume_preparation(self) -> None:
        with TemporaryDirectory() as directory:
            pipeline = FakePipeline(Path(directory))
            pipeline.fail_auth_once = True
            with self.assertRaises(AuthenticationRequired):
                pipeline.prepare(
                    run_id=RUN_ID,
                    allow_dirty=False,
                    image_relative="containers/image.sif",
                    partition="gh",
                    walltime="01:00:00",
                )
            paused = pipeline.load_state(RUN_ID)
            self.assertEqual(paused["gate"], "WAITING_FOR_AUTH")
            self.assertEqual(paused["resume_gate"], "LOCAL_VALIDATED")

            resumed = pipeline.resume(RUN_ID, poll_seconds=120, once=True)
            self.assertEqual(resumed["gate"], "AWAITING_USER_SUBMISSION")

    def test_missing_image_digest_blocks_staging(self) -> None:
        with TemporaryDirectory() as directory:
            pipeline = FakePipeline(Path(directory))
            original_remote = pipeline.remote
            digest_ready = False

            def remote(command: str) -> str:
                nonlocal digest_ready
                if ".sif.sha256" in command:
                    return f"{'d' * 64}\n" if digest_ready else "__MISSING__\n"
                return original_remote(command)

            pipeline.remote = remote
            waiting = pipeline.prepare(
                run_id=RUN_ID,
                allow_dirty=False,
                image_relative="containers/image.sif",
                partition="gh",
                walltime="01:00:00",
            )

            self.assertEqual(waiting["gate"], "WAITING_FOR_IMAGE_DIGEST")
            self.assertIn(
                "sbatch --parsable image_digest.slurm",
                waiting["image_digest_submission_command"],
            )
            self.assertTrue(
                any(path.name == "image_digest.slurm" for path, _ in pipeline.uploaded)
            )
            digest_job = (pipeline.state_dir(RUN_ID) / "image_digest.slurm").read_text(
                encoding="utf-8"
            )
            self.assertIn('ln -- "$TEMP_SIDECAR" "$SIDECAR"', digest_job)
            self.assertFalse(pipeline.synced)

            digest_ready = True
            resumed = pipeline.resume(RUN_ID, poll_seconds=120, once=True)
            self.assertEqual(resumed["gate"], "AWAITING_USER_SUBMISSION")
            self.assertTrue(pipeline.synced)

    def test_legacy_digest_failure_migrates_to_resumable_gate(self) -> None:
        with TemporaryDirectory() as directory:
            pipeline = FakePipeline(Path(directory))
            state = {
                "schema_version": 1,
                "run_id": RUN_ID,
                "study": "headroom_2_extension",
                "mode": "pilot",
                "gate": "FAILED_ENVIRONMENT",
                "created_at": "2026-09-25T12:00:00Z",
                "updated_at": "2026-09-25T12:00:00Z",
                "history": [
                    {
                        "at": "2026-09-25T12:00:00Z",
                        "gate": "FAILED_ENVIRONMENT",
                        "detail": (
                            "Container digest sidecar is missing: "
                            "/scratch/11504/ravitejg/containers/image.sif.sha256"
                        ),
                    }
                ],
                "allow_dirty": True,
                "image_relative": "containers/image.sif",
                "requested_image_sha256": None,
                "partition": "gh",
                "walltime": "01:00:00",
            }
            pipeline.save_state(state)
            original_remote = pipeline.remote

            def remote(command: str) -> str:
                if ".sif.sha256" in command:
                    return "__MISSING__\n"
                return original_remote(command)

            pipeline.remote = remote
            resumed = pipeline.resume(RUN_ID, poll_seconds=120, once=True)

            self.assertEqual(resumed["gate"], "WAITING_FOR_IMAGE_DIGEST")
            self.assertIn("image_digest_submission_command", resumed)
            self.assertEqual(resumed["source_manifest_sha256"], "c" * 64)

    def test_attach_rejects_wrong_submitted_script(self) -> None:
        with TemporaryDirectory() as directory:
            pipeline = FakePipeline(Path(directory))
            state = {
                "run_id": RUN_ID,
                "job_name": "h2x-20260925120000",
                "remote_repo": "/scratch/11504/ravitejg/source",
                "history": [],
            }
            pipeline.remote = mock.Mock(
                return_value=(
                    "JobId=123 JobName=h2x-20260925120000 UserId=ravitejg(1) "
                    "WorkDir=/scratch/11504/ravitejg/source Command=/tmp/wrong.slurm"
                )
            )
            with self.assertRaisesRegex(PipelineError, "submitted script"):
                pipeline.attach_job(state, "123")

    def test_attach_accepts_script_relative_to_verified_workdir(self) -> None:
        with TemporaryDirectory() as directory:
            pipeline = FakePipeline(Path(directory))
            state = {
                "run_id": RUN_ID,
                "job_name": "h2x-20260925120000",
                "remote_repo": "/scratch/11504/ravitejg/source",
                "history": [],
            }
            pipeline.remote = mock.Mock(
                return_value=(
                    "JobId=123 JobName=h2x-20260925120000 UserId=ravitejg(1) "
                    "WorkDir=/scratch/11504/ravitejg/source "
                    "Command=.vista_pipeline/job.slurm"
                )
            )

            pipeline.attach_job(state, "123")

            self.assertEqual(state["job_id"], "123")
            self.assertEqual(state["gate"], "QUEUED")

    def test_watch_records_running_state_without_resubmitting(self) -> None:
        with TemporaryDirectory() as directory:
            pipeline = FakePipeline(Path(directory))
            state = {
                "schema_version": 1,
                "run_id": RUN_ID,
                "gate": "QUEUED",
                "history": [],
                "job_id": "123",
                "remote_repo": "/scratch/11504/ravitejg/source",
            }
            pipeline.save_state(state)
            pipeline.query_job = mock.Mock(return_value=("RUNNING", "unknown"))

            observed = pipeline.watch(
                run_id=RUN_ID, job_id=None, poll_seconds=120, once=True
            )

            self.assertEqual(observed["gate"], "RUNNING")
            self.assertEqual(observed["job_id"], "123")

    def test_failed_job_stops_with_diagnostics(self) -> None:
        with TemporaryDirectory() as directory:
            pipeline = FakePipeline(Path(directory))
            state = {
                "schema_version": 1,
                "run_id": RUN_ID,
                "gate": "RUNNING",
                "history": [],
                "job_id": "123",
                "job_name": "h2x-20260925120000",
                "remote_repo": "/scratch/11504/ravitejg/source",
            }
            pipeline.save_state(state)
            pipeline.query_job = mock.Mock(return_value=("TIMEOUT", "1:0"))

            with self.assertRaisesRegex(PipelineError, "Vista job failed"):
                pipeline.watch(run_id=RUN_ID, job_id=None, poll_seconds=120, once=True)

            failed = pipeline.load_state(RUN_ID)
            self.assertEqual(failed["gate"], "FAILED_JOB")
            diagnostic = pipeline.state_dir(RUN_ID) / "diagnostics.json"
            self.assertTrue(diagnostic.is_file())
            self.assertEqual(
                json.loads(diagnostic.read_text())["slurm_state"], "TIMEOUT"
            )

    def test_failed_invariants_block_analysis_and_preserve_raw_result(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pipeline = FakePipeline(root)
            local_result = (
                root
                / "experiments"
                / "results"
                / f"{RUN_ID}__headroom_2_extension_pilot"
            )
            state = {
                "schema_version": 1,
                "run_id": RUN_ID,
                "gate": "RUNNING",
                "history": [],
                "remote_result": f"/scratch/11504/ravitejg/headroom_results/{local_result.name}",
                "local_result": str(local_result),
            }
            pipeline.save_state(state)

            def fake_run(args, **kwargs):
                if args[0] == "rsync":
                    local_result.mkdir(parents=True)
                    (local_result / "pilot_validation.json").write_text(
                        '{"passed": false}\n', encoding="utf-8"
                    )
                return completed(list(args))

            with mock.patch(
                "benchmarking.setup.vista_pipeline.run_command", side_effect=fake_run
            ) as run:
                with self.assertRaisesRegex(PipelineError, "invariants failed"):
                    pipeline._retrieve_verify_analyze(state)

            self.assertEqual(pipeline.load_state(RUN_ID)["gate"], "FAILED_INVARIANT")
            self.assertTrue(local_result.is_dir())
            commands = [call.args[0] for call in run.call_args_list]
            self.assertFalse(
                any(
                    "analyze_headroom_2_extension.py" in command
                    for args in commands
                    for command in args
                )
            )

    def test_successful_retrieval_retries_then_verifies_and_analyzes(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pipeline = FakePipeline(root)
            local_result = (
                root
                / "experiments"
                / "results"
                / f"{RUN_ID}__headroom_2_extension_pilot"
            )
            state = {
                "schema_version": 1,
                "run_id": RUN_ID,
                "gate": "RUNNING",
                "history": [],
                "remote_result": f"/scratch/11504/ravitejg/headroom_results/{local_result.name}",
                "local_result": str(local_result),
            }
            pipeline.save_state(state)
            attempts = 0

            def fake_run(args, **kwargs):
                nonlocal attempts
                if args[0] == "rsync":
                    attempts += 1
                    if attempts == 1:
                        raise PipelineError("transient rsync failure")
                    local_result.mkdir(parents=True)
                    (local_result / "pilot_validation.json").write_text(
                        '{"passed": true}\n', encoding="utf-8"
                    )
                if any(
                    str(argument).endswith("analyze_headroom_2_extension.py")
                    for argument in args
                ):
                    output_dir = Path(args[args.index("--output-dir") + 1])
                    output_dir.mkdir()
                    for name in (
                        "compute_h2d_vs_k.csv",
                        "mfu_prefetch_policy_table.csv",
                        "compute_and_h2d_time_vs_k.png",
                        "overlap_feasibility_vs_k.png",
                        "prefetch_limits.json",
                    ):
                        (output_dir / name).write_text("ok\n", encoding="utf-8")
                return completed(list(args))

            with (
                mock.patch(
                    "benchmarking.setup.vista_pipeline.run_command",
                    side_effect=fake_run,
                ),
                mock.patch("benchmarking.setup.vista_pipeline.time.sleep"),
            ):
                pipeline._retrieve_verify_analyze(state)

            self.assertEqual(attempts, 2)
            self.assertEqual(pipeline.load_state(RUN_ID)["gate"], "COMPLETE")
            self.assertTrue(
                (local_result / "analysis" / "prefetch_limits.json").is_file()
            )


if __name__ == "__main__":
    unittest.main()
