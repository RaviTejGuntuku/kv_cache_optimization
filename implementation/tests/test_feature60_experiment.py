"""Frozen study identity, schedule, cache boundaries, scoring and resume contract."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from implementation import feature60_experiment as study


class Feature60Tests(unittest.TestCase):
    def args(self,path,**kwargs):
        values=dict(output=Path(path),repetitions=1,through_repetition=None,systems=study.SYSTEMS,
            generation_seconds=300,session_deadline=float('inf'),completion_policy={'max_value_bytes':4096},
            model='Qwen/Qwen3-8B',revision='b968826d9c46dd6066d109eabc6255188de91218',weight_precision='bf16')
        values.update(kwargs);return SimpleNamespace(**values)

    def test_frozen_manifest_template_and_primary_schedule(self):
        tasks=study.selected_tasks()
        self.assertEqual(study.template().sha256,study.TEMPLATE_SHA)
        self.assertEqual(study.preflight(tasks)['references_checked'],60)
        schedule=list(study.schedule(tasks,1))
        self.assertEqual(sum(len(c) for _,_,_,c in schedule),240)
        self.assertEqual({s for _,_,s,_ in schedule},{'ours','xgrammar_ordered'})
        self.assertEqual({c for _,_,_,c in schedule},{('cold','resident'),('resident','cold')})
        self.assertEqual(len(list(study.schedule(tasks,3,0))),len(schedule))
        with self.assertRaises(ValueError):study.selected_tasks(ids='unknown')
        with tempfile.TemporaryDirectory() as root:
            changed=Path(root)/'tasks.json';changed.write_text('{}')
            with self.assertRaisesRegex(ValueError,'MANIFEST_CHANGED'):study.selected_tasks(changed)

    def test_scoring_is_independent_and_single_fence_logged(self):
        task=study.selected_tasks(ids='mdonigian-eval-140')[0]
        row=dict(status='invalid_json',schema_valid=False,output='```json\n'+json.dumps(task['reference'])+'\n```',
            timing={'resident_request_seconds':2,'validated_request_seconds':3})
        result=study.finish_row(task,row,{'preparation_seconds':4},'cold')
        self.assertTrue(result['semantic_score']['passed'])
        self.assertFalse(result['joint_valid']);self.assertEqual(result['status'],'invalid_json')
        self.assertEqual(result['semantic_extraction'],'single_json_fence')
        self.assertEqual(result['timing']['output_latency_seconds'],6)
        self.assertEqual(result['timing']['total_with_validation_seconds'],7)
        duplicate=study.finish_row(task,dict(status='invalid_json',output='{"a":1,"a":2}'),{'preparation_seconds':0},'resident')
        self.assertIsNone(duplicate['semantic_score']['passed'])
        self.assertEqual(duplicate['semantic_score']['reason'],'uninterpretable_document')

    def test_parseable_incomplete_response_is_not_scored(self):
        task=study.selected_tasks(ids='mdonigian-eval-140')[0]
        wire=json.dumps(task['reference'])
        row=dict(status='answer_exhaustion',output=wire,schema_valid=None)
        with patch.object(study.scoring,'score') as scorer:
            result=study.finish_row(task,row,{'preparation_seconds':0},'resident')
            scorer.assert_not_called()
        self.assertEqual(result['output'],wire)
        self.assertEqual(result['semantic_score']['reason'],'no_complete_document')
        self.assertIsNone(result['semantic_score']['passed'])
        self.assertIsNone(result['semantic_extraction'])
        self.assertFalse(result['joint_valid'])

    def test_rotated_fresh_cold_preparation_resume_and_forced_routing(self):
        tasks=study.selected_tasks()[:2];prepared=[];evaluated=[];closed=[]
        def prepare(task,system,*args):
            artifact=SimpleNamespace(serial=len(prepared),close=lambda:closed.append(artifact.serial))
            prepared.append((task['id'],system,artifact.serial))
            return artifact,dict(status='prepared',preparation_seconds=10+artifact.serial)
        def evaluate(task,system,artifact,*args,**kwargs):
            evaluated.append((task['id'],system,artifact.serial if artifact else None,kwargs))
            return dict(status='valid_completion',schema_valid=True,output=json.dumps(task['reference']),
                timing={'resident_request_seconds':2,'validated_request_seconds':3})
        with tempfile.TemporaryDirectory() as root,patch.object(study,'prepare',side_effect=prepare),patch.object(study.resident,'evaluate',side_effect=evaluate):
            args=self.args(root,systems=('ours','xgrammar_ordered','unconstrained'))
            baselines=SimpleNamespace(compilers={})
            self.assertTrue(study.run(args,tasks,baselines,None,None,SimpleNamespace(vocab_size=1),None,None,None))
            rows=[json.loads(p.read_text()) for p in Path(root).glob('rep-*/evaluations/*.json')]
            self.assertEqual(len(rows),10) # 4 constrained + 1 plain per task
            for task in tasks:
                for system in ('ours','xgrammar_ordered'):
                    cells=[r for r in rows if r['id']==task['id'] and r['system']==system]
                    cold=next(r for r in cells if r['condition']=='cold')
                    warm=next(r for r in cells if r['condition']=='resident')
                    self.assertGreater(cold['timing']['schema_preparation_seconds'],0)
                    self.assertEqual(warm['timing']['schema_preparation_seconds'],0)
            for _,system,_,options in evaluated:
                self.assertEqual(options['baseline_forced_tokens'],system=='xgrammar_ordered')
                self.assertEqual(options['decoding'],'greedy')
                if system=='ours':
                    self.assertEqual(options['schema_context'],'omit')
                    self.assertEqual(options['template_bundle'].sha256,study.TEMPLATE_SHA)
            # Resident-before-cold must allocate two distinct immutable artifacts.
            for task in tasks:
                calls=[v for v in evaluated if v[0]==task['id'] and v[1]=='xgrammar_ordered']
                idx=tasks.index(task)
                if (idx+1)%2:
                    self.assertNotEqual(calls[0][2],calls[1][2])
            before=len(evaluated)
            self.assertTrue(study.run(args,tasks,baselines,None,None,SimpleNamespace(vocab_size=1),None,None,None))
            self.assertEqual(len(evaluated),before)

    def test_short_context_routes_only_ours_and_keeps_forced_baseline(self):
        task=study.selected_tasks()[0]
        with tempfile.TemporaryDirectory() as root,patch.object(study,'prepare') as prepare,patch.object(study.resident,'evaluate') as evaluate:
            args=self.args(root,context_mode='independent')
            prepare.side_effect=lambda *a:(SimpleNamespace(close=lambda:None),dict(status='prepared',preparation_seconds=0))
            evaluate.side_effect=lambda *a,**kw:dict(status='execution_configuration_rejection',generation_ran=False,timing={})
            self.assertTrue(study.run(args,[task],SimpleNamespace(compilers={}),None,None,None,None,None,None))
            self.assertEqual(evaluate.call_count,4)
            for call in evaluate.call_args_list:
                system=call.args[1]
                if system=='ours':
                    self.assertEqual(call.kwargs['context_mode'],'independent')
                    self.assertNotIn('template_bundle',call.kwargs)
                else:
                    self.assertNotIn('context_mode',call.kwargs)
                    self.assertTrue(call.kwargs['baseline_forced_tokens'])
            rows=[json.loads(p.read_text()) for p in Path(root).glob('rep-*/evaluations/*.json')]
            self.assertTrue(all(r['status']=='execution_configuration_rejection' for r in rows))
            self.assertTrue(all(r['semantic_score']['passed'] is None for r in rows))
        with self.assertRaisesRegex(ValueError,'UNKNOWN_CONTEXT_MODE'):
            study.prompt_options(SimpleNamespace(context_mode='unknown'))

    def test_stage_stops_without_claiming_full_completion(self):
        with tempfile.TemporaryDirectory() as root,patch.object(study,'prepare') as prepare:
            args=self.args(root,systems=('ours',),context_mode='independent',through_task=0)
            prepare.return_value=(None,dict(status='compiler_rejection',preparation_seconds=0))
            self.assertFalse(study.run(args,study.selected_tasks()[:2],None,None,None,None,None,None,None))
            rows=list(Path(root).glob('rep-*/evaluations/*.json'))
            self.assertEqual(len(rows),2)
            self.assertEqual({json.loads(p.read_text())['id'] for p in rows},{study.selected_tasks()[0]['id']})

    def test_reserved_cells_are_not_retried(self):
        task=study.selected_tasks()[0]
        with tempfile.TemporaryDirectory() as root,patch.object(study,'prepare') as prepare:
            args=self.args(root,systems=('ours',))
            for condition in ('cold','resident'):
                p=Path(root)/'rep-0'/'started'/f'{task["id"]}__ours__{condition}.json'
                p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
            self.assertTrue(study.run(args,[task],None,None,None,None,None,None,None))
            prepare.assert_not_called()
            outcomes=[json.loads(p.read_text())['status'] for p in Path(root).glob('rep-0/evaluations/*.json')]
            self.assertEqual(outcomes,['interrupted','interrupted'])

    def test_session_lease_never_shortens_document_cap(self):
        with tempfile.TemporaryDirectory() as root,patch.object(study,'prepare') as prepare:
            args=self.args(root,session_deadline=0)
            self.assertFalse(study.run(args,study.selected_tasks()[:1],None,None,None,None,None,None,None))
            prepare.assert_not_called();self.assertFalse(list(Path(root).rglob('*.json')))

    def test_compiler_cache_reset_before_each_fresh_preparation(self):
        with patch.object(study.COMPILED_SCHEMA_CACHE,'clear') as clear,patch.object(study.shared,'prepare') as prepare:
            def inner(*args):
                clear.assert_called_once();return None,dict(status='compiler_rejection',preparation_seconds=1)
            prepare.side_effect=inner
            _,info=study.prepare({},'ours',None,None,None,SimpleNamespace(vocab_size=1),{})
            self.assertTrue(info['fresh_schema_preparation'])


if __name__=='__main__':unittest.main()
