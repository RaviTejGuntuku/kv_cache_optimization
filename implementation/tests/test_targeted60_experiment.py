"""CPU contracts for paired timing, resumability, and known-loop suppression."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from implementation import targeted60_experiment as run


class TargetedStudyTests(unittest.TestCase):
    def task(self, identity='a'):
        return dict(id=identity,schema={'type':'null'},reference=None,
                    input={'prompt_or_description':'Return null'},stratum='control')

    def args(self,path,**kwargs):
        return SimpleNamespace(output=Path(path),repetitions=3,max_new_pairs=None,
                               generation_seconds=300,seed=0,shard_index=0,**kwargs)

    def test_shards_are_disjoint_complete_and_reproducible(self):
        tasks=[dict(self.task(str(i)),reference='x'*i,stratum=str(i%3)) for i in range(60)]
        actual=run.task_shards(tasks,4)
        self.assertEqual([len(x) for x in actual],[15]*4)
        self.assertEqual({t['id'] for s in actual for t in s},{t['id'] for t in tasks})
        self.assertEqual(actual,run.task_shards(list(reversed(tasks)),4))

    def test_finish_row_excludes_validation_and_scoring(self):
        fake=SimpleNamespace(score=lambda task,value:dict(status='semantic_pass',passed=True))
        row=dict(status='valid_completion',schema_valid=True,output='null',
                 timing={'resident_request_seconds':2.,'validated_request_seconds':102.,'validation_seconds':100.})
        with patch.dict('sys.modules',{'implementation.targeted_semantic_scoring':fake}):
            got=run.finish_row(self.task(),row,{'preparation_seconds':3.},'cold')
        self.assertEqual(got['timing']['output_latency_seconds'],5.)
        self.assertEqual(got['timing']['total_with_validation_seconds'],105.)
        self.assertTrue(got['joint_valid'])

    def test_validator_failure_has_own_status(self):
        row=dict(status='runtime_failure',error='node missing',timing={'validation_seconds':.001,
             'resident_request_seconds':2.,'validated_request_seconds':2.001})
        got=run.finish_row(self.task(),row,{'preparation_seconds':3.},'resident')
        self.assertEqual(got['status'],'validator_infrastructure_error')
        self.assertEqual(got['timing']['output_latency_seconds'],2.)

    def test_only_confirmed_loops_suppress_repetitions(self):
        with tempfile.TemporaryDirectory() as d:
            p=run.cell_path(Path(d),0,'a','ours','cold');p.parent.mkdir(parents=True)
            p.write_text(json.dumps({'status':'generation_deadline','partial_output':'{"x":"'+(' '*2048)}))
            self.assertIsNone(run.previous_stop(Path(d),2,'a','ours'))
            p.write_text(json.dumps({'status':'generation_deadline','partial_output':'null'+(' '*2048)}))
            self.assertEqual(run.previous_stop(Path(d),2,'a','ours')[0],'not_run_known_loop')

    def test_same_artifact_per_pair_rebuilt_each_repetition_and_resume_skips(self):
        with tempfile.TemporaryDirectory() as d:
            artifacts=[];seen=[]
            def prepare(*args):
                artifact=object();artifacts.append(artifact)
                return artifact,{'status':'prepared','preparation_seconds':3.}
            def evaluate(task,system,artifact,*args,**kwargs):
                seen.append((task['id'],artifact))
                return {'id':task['id'],'system':system,'status':'valid_completion',
                        'schema_valid':True,'output':'null','timing':{'resident_request_seconds':2.,'validated_request_seconds':2.1}}
            scorer=SimpleNamespace(score=lambda *a:dict(status='semantic_pass',passed=True))
            with patch.object(run,'SYSTEMS',('unconstrained',)),patch.object(run,'prepare',side_effect=prepare), \
                 patch.object(run.resident,'evaluate',side_effect=evaluate), \
                 patch.dict('sys.modules',{'implementation.targeted_semantic_scoring':scorer}):
                args=self.args(d)
                self.assertTrue(run.run_pairs(args,[self.task('a'),self.task('b')],None,None,None,SimpleNamespace(vocab_size=1),None,None,None))
                self.assertEqual([i for i,_ in seen],['a','a','b','b']*3)
                self.assertEqual(len(artifacts),6)
                for i in range(0,len(seen),2):self.assertIs(seen[i][1],seen[i+1][1])
                before=len(seen)
                run.run_pairs(args,[self.task('a'),self.task('b')],None,None,None,SimpleNamespace(vocab_size=1),None,None,None)
                self.assertEqual(len(seen),before)
                row=json.loads(run.cell_path(Path(d),2,'b','unconstrained','resident').read_text())
                self.assertEqual(row['timing']['schema_preparation_seconds'],0)

    def test_interrupted_cell_is_never_retried(self):
        with tempfile.TemporaryDirectory() as d:
            started=Path(d)/'rep-0/started/a__unconstrained__cold.json';started.parent.mkdir(parents=True)
            started.write_text('{}')
            with patch.object(run,'SYSTEMS',('unconstrained',)), \
                 patch.object(run,'prepare',return_value=(None,{'status':'compiler_rejection','preparation_seconds':0})):
                args=self.args(d);args.repetitions=1
                run.run_pairs(args,[self.task()],None,None,None,SimpleNamespace(vocab_size=1),None,None,None)
            result=json.loads(run.cell_path(Path(d),0,'a','unconstrained','cold').read_text())
            self.assertEqual(result['status'],'interrupted')

    def test_reference_manual_review_is_allowed_but_missing_rubric_is_not(self):
        fake=SimpleNamespace(score=lambda *a:dict(status='unscored',passed=None,issues=[{'disposition':'review'}]))
        with patch.dict('sys.modules',{'implementation.targeted_semantic_scoring':fake}), \
             patch.object(run,'validator_for',return_value=SimpleNamespace(is_valid=lambda x:True)):
            self.assertEqual(run.preflight([self.task()])['reference_manual_review'],['a'])
            fake.score=lambda *a:dict(status='unscored',passed=None,issues=[{'reason':'missing_rubric'}])
            with self.assertRaisesRegex(RuntimeError,'SEMANTIC_PREFLIGHT_FAILED'):run.preflight([self.task()])

    def test_first_repetition_barrier_does_not_mark_all_repeats_complete(self):
        with tempfile.TemporaryDirectory() as d:
            args=self.args(d);args.through_repetition=0
            with patch.object(run,'SYSTEMS',('unconstrained',)), \
                 patch.object(run,'prepare',return_value=(None,{'status':'compiler_rejection','preparation_seconds':0})):
                self.assertFalse(run.run_pairs(args,[self.task()],None,None,None,SimpleNamespace(vocab_size=1),None,None,None))
            self.assertFalse((Path(d)/'rep-1').exists())

    def test_changed_resume_configuration_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'manifest.json'
            run.save_once(p,{'seed':0});run.save_once(p,{'seed':0})
            with self.assertRaisesRegex(RuntimeError,'RESUME_CONFIGURATION_CHANGED'):run.save_once(p,{'seed':1})


if __name__=='__main__':unittest.main()
