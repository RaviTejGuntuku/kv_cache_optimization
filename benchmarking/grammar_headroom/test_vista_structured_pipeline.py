import contextlib
import io
import json
import os
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import vista_structured_pipeline as pipeline


class VistaPipelineTests(unittest.TestCase):
    def simulate(self, valid=True, unchanged=True, forecast=1000, lag=False, resume=False):
        submissions=[]
        missed=[]
        with tempfile.TemporaryDirectory() as tmp:
            previous=Path.cwd()
            os.chdir(tmp)
            Path('experiments/results').mkdir(parents=True)
            for name in ['scripts/execute_structured_generation_vista.sh','containers/vista_structured_generation.slurm']:
                path=Path(name); path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text((previous/name).read_text())
            def command(args):
                if args[0]=='rsync':
                    if args[-2] in ['scripts/execute_structured_generation_vista.sh','containers/vista_structured_generation.slurm']:
                        return ''
                    root=Path('experiments/results')/args[-2].split('/')[-1]
                    (root/'analysis').mkdir(parents=True)
                    (root/'analysis/validation.json').write_text(json.dumps(dict(passed=valid)))
                    (root/'run_manifest.json').write_text(json.dumps(dict(
                        code_hashes={'runner.py':'good'},representation_hashes={},workers=2,
                        planned_cells=[dict(system=s) for s in ['unconstrained','xgrammar','llguidance']])))
                elif args[0]=='ssh':
                    text=args[-1]
                    if text.startswith('sacct'):
                        job=text.split()[3]
                        if lag and job=='456' and not missed:
                            missed.append(job)
                            return ''
                        return job+'|COMPLETED|2026-11-10T07:16:44|00:10:00|0:0'
                    if text.startswith('squeue') and '%T|' in text:
                        return 'RUNNING|2026-11-10T07:16:44|00:00:01'
                    if text.startswith('head'):
                        phase='pilot' if '123.out' in text else 'full'
                        return 'STAGE starting run=20261110T131644Z__structured_generation_headroom_'+phase
                    if text.startswith('sha256sum'):
                        if text.endswith('.sh') or text.endswith('.slurm'):
                            name=text.split('/kv_cache_research/')[1]
                            return hashlib.sha256(Path(name).read_bytes()).hexdigest()+'  '+name
                        return ('good' if unchanged else 'bad')+'  /scratch/11504/ravitejg/kv_cache_research/benchmarking/grammar_headroom/runner.py'
                    if 'sbatch --parsable' in text:
                        submissions.append(text)
                        return str((456 if resume else 455)+len(submissions))
                return ''
            argv=['pipeline','--pilot-job','123']
            if resume:
                name='20261110T131644Z__structured_generation_headroom_pilot'
                command(['rsync','host:/remote/'+name,'experiments/results/'])
                argv+=['--verified-pilot','experiments/results/'+name,'--resume-full-job','456',
                       '--full-run-name','20261110T133442Z__structured_generation_headroom_full']
            try:
                with patch.object(pipeline,'command',side_effect=command), \
                     patch.object(pipeline,'projected_full_seconds',return_value=forecast), \
                     patch.object(pipeline,'verify'),patch.object(pipeline.time,'sleep'), \
                     patch('sys.argv',argv),contextlib.redirect_stdout(io.StringIO()):
                    try:
                        pipeline.main()
                    except RuntimeError:
                        return submissions,False
                return submissions,True
            finally:
                os.chdir(previous)

    def test_no_submission_after_failed_validation(self):
        self.assertEqual(self.simulate(valid=False),([],False))

    def test_no_submission_after_input_change(self):
        self.assertEqual(self.simulate(unchanged=False),([],False))

    def test_no_submission_when_dev_limit_would_be_exceeded(self):
        self.assertEqual(self.simulate(forecast=30000),([],False))

    def test_long_study_uses_two_consecutive_two_node_jobs(self):
        submissions,complete=self.simulate(forecast=14000)
        self.assertTrue(complete)
        self.assertEqual(len(submissions),2)
        self.assertTrue(all('--nodes=2 --ntasks=2' in text and 'TOTAL_WORKERS=4' in text for text in submissions))
        self.assertIn('WORKER_OFFSET=0',submissions[0])
        self.assertIn('WORKER_OFFSET=2',submissions[1])

    def test_new_job_accounting_lag_uses_controller_without_resubmitting(self):
        submissions,complete=self.simulate(lag=True)
        self.assertTrue(complete)
        self.assertEqual(len(submissions),1)

    def test_resume_does_not_resubmit_first_batch(self):
        submissions,complete=self.simulate(forecast=14000,resume=True)
        self.assertTrue(complete)
        self.assertEqual(len(submissions),1)
        self.assertIn('WORKER_OFFSET=2',submissions[0])

    def test_verified_pilot_submits_exactly_two_full_nodes(self):
        submissions,complete=self.simulate()
        self.assertTrue(complete)
        self.assertEqual(len(submissions),1)
        self.assertIn('--nodes=2 --ntasks=2',submissions[0])
        self.assertIn('--time=02:00:00',submissions[0])

    def test_four_logical_shards_merge_across_two_jobs(self):
        from .structured_generation_protocol import plan, MODEL_REGISTRY
        from .structured_generation_merge import merge
        models=[m for m in MODEL_REGISTRY if m[0]=='Qwen/Qwen3-8B']
        cohort=[c for phase in ['primary','warm'] for c in plan(phase,models) if c['system']!='lmql']
        positions={task:i for i,task in enumerate(dict.fromkeys(c['task_id'] for c in cohort))}
        with tempfile.TemporaryDirectory() as tmp:
            roots=[]
            for worker in range(4):
                root=Path(tmp)/str(worker); roots.append(root)
                own=[c for c in cohort if positions[c['task_id']]%4==worker]
                for cell in own:
                    path=root/'raw'/cell['attempt_id']/'final.json'
                    path.parent.mkdir(parents=True); path.write_text(json.dumps(cell))
                manifest=dict(experiment='structured_generation_headroom',phase='full',purpose='study',
                    cohort_cells=cohort,planned_cells=own,platform='vista',budgets={},packages={},
                    code_hashes={},workers=4,worker_index=worker,job_id=100+worker//2,
                    started_at=1,finished_at=2)
                (root/'run_manifest.json').write_text(json.dumps(manifest))
                self.assertEqual(len(own),36)
            result=merge(Path(tmp)/'merged',roots)
            self.assertEqual(len(result['planned_cells']),144)
            self.assertEqual({m['job_id'] for m in result['worker_manifests']},{100,101})


if __name__=='__main__':
    unittest.main()
