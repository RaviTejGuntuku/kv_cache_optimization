"""CPU-only optimizer evaluation integrity; no model or GPU allocation."""
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from implementation.prompt_optimization_tacc import LocalEvaluator, check_split, digest
from implementation.prompt_template_bundle import TemplateBundle
from implementation.tests.test_resident_experiment import Session, Tokenizer


class PromptOptimizationTests(unittest.TestCase):
    task = dict(id='fixture', schema={'type':'string'},
        input={'prompt_or_description':'SOURCE_ONLY: choose the supplied value'},
        reference='REFERENCE_SECRET', upstream_record={'answer':'UPSTREAM_SECRET'})

    def evaluator(self, path, artifact=None):
        evaluator=LocalEvaluator.__new__(LocalEvaluator)
        evaluator.args=SimpleNamespace(output=path,generation_seconds=300,
            session_deadline=time.time()+600,seed=0,schema_context='omit',weight_precision='bf16')
        evaluator.backend=SimpleNamespace(seed_phase=lambda seed:None)
        evaluator.model_id='Qwen/Qwen3-8B';evaluator.revision='a'*40
        evaluator.model=None;evaluator.tokenizer=Tokenizer();evaluator.session_type=Session
        evaluator.artifacts={digest(self.task['schema']):artifact}
        evaluator.counter=0;evaluator.reflections=0
        return evaluator

    def test_no_administrative_deadline_preserves_generation_cap(self):
        evaluator = self.evaluator(Path('.'))
        evaluator.args.session_deadline = None
        self.assertEqual(evaluator.seconds_remaining(), 300)

    def test_split_rejects_overlap_unknown_duplicate_and_empty(self):
        tasks=[{'id':name} for name in ('a','b','c')]
        split={'train':['a'],'validation':['b'],'screen':['c']}
        self.assertEqual(set(check_split(tasks,split)),{'a','b','c'})
        for changed in ({'train':['a','a']},{'train':['c']},{'validation':['unknown']},{'screen':[]}):
            with self.assertRaises(ValueError):check_split(tasks,dict(split,**changed))

    def test_family_overlap_and_duplicate_source_ids_are_rejected(self):
        tasks=[{'id':name} for name in ('a','b','c')]
        split={'train':['a'],'validation':['b'],'screen':['c'],
               'family_by_id':{'a':'same','b':'same','c':'other'}}
        with self.assertRaisesRegex(ValueError,'FAMILY_OVERLAP'):check_split(tasks,split)
        with self.assertRaisesRegex(ValueError,'DUPLICATE_TASK_IDS'):
            check_split(tasks+[tasks[0]],split)

    def test_cli_passes_real_optimizer_contract_without_screen_leak(self):
        import hashlib
        from implementation.prompt_optimization_tacc import main
        tasks=[dict(self.task,id=name) for name in ('train','validation','screen')]
        fake=SimpleNamespace(counter=0,reflections=0,reflect=lambda messages:'',close=lambda:None)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);taskfile=root/'tasks.json';taskfile.write_text(json.dumps({'tasks':tasks}))
            splitfile=root/'split.json';splitfile.write_text(json.dumps(dict(
                task_manifest_sha256=hashlib.sha256(taskfile.read_bytes()).hexdigest(),
                train=['train'],validation=['validation'],screen=['screen'])))
            argv=['optimizer','--output',str(root/'run'),'--stage','optimize','--tasks',str(taskfile),
                  '--split',str(splitfile),'--budget','12','--source-revision','test',
                  '--session-deadline',str(time.time()+600)]
            with patch('sys.argv',argv),patch('implementation.prompt_optimization_tacc.LocalEvaluator',return_value=fake), \
                 patch('implementation.gepa_prompt_optimizer.optimize_templates') as optimize:
                main()
            kwargs=optimize.call_args.kwargs
            self.assertEqual(kwargs['max_metric_calls'],12)
            self.assertEqual([t['id'] for t in kwargs['trainset']],['train'])
            self.assertEqual([t['id'] for t in kwargs['valset']],['validation'])
            self.assertIs(kwargs['evaluator'],fake)
            self.assertIn('screen',kwargs['forbidden_terms'])

    def test_frozen_split_excludes_fixed12_from_training_and_validation(self):
        from implementation.optimization_pilot import selected_tasks
        spec=Path('experiments/specs/prompt_optimization_tacc')
        split=json.loads((spec/'split.json').read_text())
        tasks=selected_tasks(Path('experiments/specs/targeted_semantic60/tasks.json'))
        check_split(tasks,split)
        fixed={'M-eval-140','S03','M-eval-176','M-eval-052','M-eval-262','M-eval-253',
               'M-eval-286','T17','T03','B-kb_159_Normalized','B-kb_899_Normalized','B-kb_1095_Normalized'}
        self.assertEqual(set(split['screen']),fixed)
        self.assertFalse(fixed & set(split['train']))
        self.assertFalse(fixed & set(split['validation']))

    def test_real_resident_handoff_excludes_references_and_preserves_bundle(self):
        seen=[]
        def generate(session, task, *, task_id, observer, schema_context, template_bundle, context_mode):
            self.assertEqual(context_mode, 'preserve')
            seen.append((task,template_bundle,schema_context))
            for event in ('generator_ready','generation_done','validation_start','validation_done'):
                observer(event)
            return dict(result={'status':'success','value':'source value'},output='"source value"',schema_valid=True)
        artifact=SimpleNamespace(generate_semantic=generate,
            _holes=SimpleNamespace(client=SimpleNamespace(command=lambda **kw:{})))
        candidate={'value':'Use source evidence.'}
        with tempfile.TemporaryDirectory() as tmp:
            evaluator=self.evaluator(Path(tmp),artifact)
            with patch('implementation.prompt_optimization_tacc.score',return_value={'passed':True,'status':'semantic_pass'}) as score:
                result=evaluator(candidate,self.task)
            self.assertTrue(result['semantic_pass'])
            self.assertTrue(result['schema_valid'])
            self.assertEqual(seen,[(self.task['input']['prompt_or_description'],TemplateBundle.from_candidate(candidate),'omit')])
            self.assertNotIn('REFERENCE_SECRET',seen[0][0]);self.assertNotIn('UPSTREAM_SECRET',seen[0][0])
            score.assert_called_once_with(self.task,'source value')
            reservation=json.loads((Path(tmp)/'documents/00001/reservation.json').read_text())
            self.assertEqual(reservation['template_sha256'],seen[0][1].sha256)
            self.assertEqual(reservation['retries'],0)
            self.assertTrue((Path(tmp)/'documents/00001/result.json').exists())

    def test_schema_invalid_and_hidden_invariant_failure_fail_closed_with_evidence(self):
        rows=[dict(status='valid_completion',schema_valid=False,output='"bad"'),
              dict(status='valid_completion',output='"bad"'),
              dict(status='runtime_failure',error_type='AssertionError',
                   error='SCHEMA_VIOLATING_SEMANTIC_SUCCESS')]
        for row in rows:
            with self.subTest(row=row),tempfile.TemporaryDirectory() as tmp:
                evaluator=self.evaluator(Path(tmp))
                with patch('implementation.prompt_optimization_tacc.resident.evaluate',return_value=dict(row)), \
                     patch('implementation.prompt_optimization_tacc.score',return_value={'passed':True}):
                    with self.assertRaisesRegex(RuntimeError,'CONFORMANCE'):
                        evaluator({},self.task)
                self.assertTrue((Path(tmp)/'documents/00001/result.json').exists())

    def test_expired_administrative_limit_does_not_start_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            evaluator=self.evaluator(Path(tmp));evaluator.args.session_deadline=time.time()-1
            with self.assertRaisesRegex(TimeoutError,'ADMINISTRATIVE_SESSION_LIMIT'):
                evaluator({},self.task)
            self.assertEqual(evaluator.counter,0)
            self.assertFalse((Path(tmp)/'documents').exists())


if __name__=='__main__':unittest.main()
