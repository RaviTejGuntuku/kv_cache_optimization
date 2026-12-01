"""Launcher safety/control-flow tests; no SSH, GPU, install, or Slurm submission."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

LAUNCHER=Path(__file__).with_name('execute_prompt_optimization_vista.sh').resolve()

class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.bin=self.root/'bin';self.bin.mkdir()
        self.scratch=self.root/'scratch';self.repo=self.scratch/'kv_cache_research'
        self.env=dict(os.environ,PATH=str(self.bin)+os.pathsep+os.environ['PATH'],
            SCRATCH=str(self.scratch),RUN_NAME='20261201T000000Z__prompt_optimization_tacc_pilot',
            SOURCE_REVISION='a'*40,SLURM_JOB_ID='123',SLURM_NNODES='1',
            COMMAND_LOG=str(self.root/'commands.log'))
        self.command('uname','echo aarch64')
        self.command('date','echo 1000')
        self.command('squeue','echo 2030-01-01T00:00:00')
        self.command('date','if [[ "$1" == -d ]]; then echo 4600; else echo 1000; fi')
        self.command('module',':')
        self.command('sha256sum','if [[ "$1" == -c ]]; then cat >/dev/null; exit "${FAIL_IMAGE:-0}"; fi; echo "0123456789abcdef  $1"')
        self.command('apptainer','printf "%s\\n" "$*" >> "$COMMAND_LOG"; cat >/dev/null')
        paths=['containers/kv-cache-research_vista-cu128.sif','headroom-toolchain/READY',
            'kv_cache_research/experiments/specs/prompt_optimization_tacc/requirements-optimizer.txt',
            'kv_cache_research/experiments/specs/prompt_optimization_tacc/split.json',
            'kv_cache_research/experiments/specs/targeted_semantic60/tasks.json',
            'kv_cache_research/experiments/specs/structured_generation_headroom/requirements-smoke.txt',
            'kv_cache_research/implementation/prompt_optimization_tacc.py']
        for name in paths:
            p=self.scratch/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('gepa==0.1.4\n')
        (self.scratch/'structured-generation-deps-0123456789ab').mkdir()

    def command(self,name,body):
        path=self.bin/name;path.write_text('#!/usr/bin/env bash\n'+body+'\n');path.chmod(0o755)

    def run_launcher(self):
        return subprocess.run(['bash',str(LAUNCHER)],env=self.env,text=True,capture_output=True,stdin=subprocess.DEVNULL)

    def test_no_allocation_rejected_before_side_effects(self):
        self.env.pop('SLURM_JOB_ID');r=self.run_launcher()
        self.assertEqual(r.returncode,2);self.assertIn('authorized Vista allocation',r.stderr)
        self.assertFalse((self.root/'commands.log').exists())

    def test_reproducibility_dispatch(self):
        self.env['EXPERIMENT_MODE'] = 'reproducibility'
        self.env['RUN_NAME'] = '20261201T000000Z__prompt_reproducibility_tacc_pilot'
        result = self.run_launcher()
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = (self.root/'commands.log').read_text()
        self.assertIn('--stage evaluate --strict-determinism --repetitions 3', commands)
        self.assertIn('--ids M-eval-179 M-eval-052 M-eval-364', commands)
        self.assertIn('CUBLAS_WORKSPACE_CONFIG=:4096:8', commands)

    def test_comparison_dispatch(self):
        self.env['EXPERIMENT_MODE'] = 'comparison'
        self.env['RUN_NAME'] = '20261201T000000Z__prompt_comparison_tacc_full'
        result = self.run_launcher()
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = (self.root/'commands.log').read_text()
        self.assertIn('--stage compare --strict-determinism --repetitions 1', commands)
        self.assertNotIn('--ids ', commands)

    def test_multi_node_rejected(self):
        self.env['SLURM_NNODES']='2';r=self.run_launcher()
        self.assertEqual(r.returncode,2);self.assertIn('exactly one node',r.stderr)

    def test_foreign_architecture_rejected(self):
        self.command('uname','echo x86_64');r=self.run_launcher()
        self.assertEqual(r.returncode,2);self.assertIn('ARM64',r.stderr)

    def test_missing_image_does_not_bootstrap(self):
        (self.scratch/'containers/kv-cache-research_vista-cu128.sif').unlink();r=self.run_launcher()
        self.assertEqual(r.returncode,2);self.assertIn('no image/toolchain bootstrap',r.stderr)
        self.assertFalse((self.root/'commands.log').exists())

    def test_hash_mismatch_never_executes_image(self):
        self.env['FAIL_IMAGE']='1';r=self.run_launcher()
        self.assertNotEqual(r.returncode,0);self.assertFalse((self.root/'commands.log').exists())

    def test_pilot_dispatch_and_fresh_directory(self):
        r=self.run_launcher();self.assertEqual(r.returncode,0,r.stdout+r.stderr)
        commands=(self.root/'commands.log').read_text()
        self.assertIn('--stage optimize --schema-context omit',commands)
        self.assertIn('--model Qwen/Qwen3-8B --weight-precision bf16 --budget 12',commands)
        self.assertIn('--session-deadline 4480 --generation-seconds 300',commands)
        self.assertIn('timeout --signal=TERM --kill-after=30 3480',commands)
        self.assertIn('pip install --no-deps --target /scratch/prompt-optimizer-deps-',commands)
        self.assertIn('finalize_headroom_results.py',commands)
        r=self.run_launcher();self.assertEqual(r.returncode,2);self.assertIn('never reuse',r.stderr)

    def test_existing_unready_dependency_directory_blocked(self):
        (self.scratch/'prompt-optimizer-deps-0123456789ab').mkdir();r=self.run_launcher()
        self.assertEqual(r.returncode,2);self.assertIn('Incomplete optimizer overlay',r.stderr)
        self.assertNotIn('pip install',(self.root/'commands.log').read_text())

if __name__=='__main__':unittest.main()
