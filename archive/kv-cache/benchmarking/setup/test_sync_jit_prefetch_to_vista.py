from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
SYNC = ROOT / "benchmarking" / "setup" / "sync_jit_prefetch_to_vista.sh"


class SyncJITPrefetchToVistaTest(unittest.TestCase):
    def test_sync_uses_exact_identity_and_includes_jit_bundle(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            log = root / "commands.log"
            master = root / "master"
            (bin_dir / "ssh").write_text(
                """#!/usr/bin/env bash
set -euo pipefail
printf 'ssh\\t%s\\n' "$*" >> "$FAKE_LOG"
if [[ " $* " == *" -O check "* ]]; then [[ -e "$FAKE_MASTER" ]]; exit; fi
if [[ " $* " == *" -M "* ]]; then touch "$FAKE_MASTER"; exit 0; fi
if [[ "$*" == *"SCRATCH"* ]]; then printf '/scratch/11504/ravitejg'; fi
"""
            )
            (bin_dir / "rsync").write_text(
                """#!/usr/bin/env bash
set -euo pipefail
printf 'rsync\\t%s\\n' "$*" >> "$FAKE_LOG"
"""
            )
            (bin_dir / "ssh").chmod(0o755)
            (bin_dir / "rsync").chmod(0o755)
            completed = subprocess.run(
                ["bash", str(SYNC), "ravitejg"],
                cwd=ROOT,
                env={
                    **os.environ,
                    "PATH": f"{bin_dir}:{os.environ['PATH']}",
                    "FAKE_LOG": str(log),
                    "FAKE_MASTER": str(master),
                    "VISTA_SSH_CONTROL_DIR": str(root / "control"),
                },
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            rsync_line = next(
                line
                for line in log.read_text().splitlines()
                if line.startswith("rsync\t")
            )
            self.assertIn("vista_jit_prefetch_pilot.slurm", rsync_line)
            self.assertIn("sglang_jit_prefetch.patch", rsync_line)
            self.assertIn("ravitejg@vista.tacc.utexas.edu", rsync_line)
            self.assertNotIn("/sglang/python/sglang/***", rsync_line)

    def test_rejects_wrong_identity(self) -> None:
        completed = subprocess.run(
            ["bash", str(SYNC), "wrong-user", "/scratch/example"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("requires ravitejg@vista.tacc.utexas.edu", completed.stderr)


if __name__ == "__main__":
    unittest.main()
