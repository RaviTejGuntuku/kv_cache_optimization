from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


REPO_ROOT = Path(__file__).resolve().parents[2]
SYNC_SCRIPT = REPO_ROOT / "benchmarking" / "setup" / "sync_asap_prefetch_to_vista.sh"


class SyncAsapPrefetchToVistaTest(unittest.TestCase):
    def test_one_master_is_reused_for_probe_mkdir_and_rsync(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            log = root / "commands.log"
            master = root / "master.started"
            control_dir = root / "control"
            ssh = bin_dir / "ssh"
            ssh.write_text(
                """#!/usr/bin/env bash
set -euo pipefail
printf 'ssh\\t%s\\n' "$*" >> "$FAKE_LOG"
if [[ " $* " == *" -O check "* ]]; then
  [[ -e "$FAKE_MASTER" ]]
  exit
fi
if [[ " $* " == *" -M "* ]]; then
  touch "$FAKE_MASTER"
  exit 0
fi
if [[ "$*" == *"SCRATCH"* ]]; then
  printf '/scratch/11504/ravitejg'
fi
""",
                encoding="utf-8",
            )
            rsync = bin_dir / "rsync"
            rsync.write_text(
                """#!/usr/bin/env bash
set -euo pipefail
printf 'rsync\\t%s\\n' "$*" >> "$FAKE_LOG"
""",
                encoding="utf-8",
            )
            ssh.chmod(0o755)
            rsync.chmod(0o755)
            env = {
                **os.environ,
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "FAKE_LOG": str(log),
                "FAKE_MASTER": str(master),
                "VISTA_SSH_CONTROL_DIR": str(control_dir),
            }

            completed = subprocess.run(
                ["bash", str(SYNC_SCRIPT), "ravitejg"],
                cwd=REPO_ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            lines = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                len([line for line in lines if line.startswith("ssh\t-M ")]), 1
            )
            control_path = str(control_dir / "master")
            ssh_work = [
                line
                for line in lines
                if line.startswith("ssh\t")
                and " -O check " not in f" {line} "
                and not line.startswith("ssh\t-M ")
            ]
            self.assertEqual(len(ssh_work), 2, lines)
            self.assertTrue(
                all(f"-S {control_path}" in line for line in ssh_work), lines
            )
            rsync_line = next(line for line in lines if line.startswith("rsync\t"))
            self.assertIn(f"ssh -S {control_path} -o BatchMode=yes", rsync_line)
            self.assertIn("vista_asap_prefetch_image.slurm", rsync_line)
            self.assertIn(
                "ravitejg@vista.tacc.utexas.edu:/scratch/11504/ravitejg/kv_cache_research/",
                rsync_line,
            )

    def test_rejects_a_different_remote_identity_before_connecting(self) -> None:
        completed = subprocess.run(
            ["bash", str(SYNC_SCRIPT), "someone-else", "/scratch/example"],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("requires ravitejg@vista.tacc.utexas.edu", completed.stderr)


if __name__ == "__main__":
    unittest.main()
