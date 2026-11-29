import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from implementation.experiment1_gpu import (configurations,load_tasks,pending_cells,
    cell_id,baseline_prompt,classify_exception,classify_ours,timed_session_class,run_attempt)


class Experiment1GpuTests(unittest.TestCase):
    def test_frozen_twelve_and_wave_counts(self):
        tasks=load_tasks()
        self.assertEqual(len(tasks),12)
        self.assertEqual(tasks[0]['id'],'S06')
        self.assertEqual(len(configurations('pilot')),4)
        self.assertEqual(len(configurations('full')),12)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pilot=list(pending_cells(tasks,'pilot',root))
            full=list(pending_cells(tasks,'full',root))
            self.assertEqual(len(pilot),48)
            self.assertEqual(len(full),144)
            self.assertEqual(pilot,full[:48])
            off=list(pending_cells(tasks,'no-reasoning',root))
            self.assertEqual(len(off),72)
            self.assertEqual(off,[cell for cell in full if not cell[1][2]])
            self.assertTrue(all(not cell[1][2] for cell in off))

    def test_resume_skips_failed_completed_and_interrupted_cells(self):
        tasks=load_tasks()[:1]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cells=list(pending_cells(tasks,'pilot',root))
            for directory,index in [('attempts',0),('started',1)]:
                (root/directory).mkdir()
                (root/directory/(cells[index][2]+'.json')).write_text('{"status":"runtime_failure"}')
            pending=list(pending_cells(tasks,'pilot',root))
            self.assertEqual([x[2] for x in pending],[x[2] for x in cells[2:]])

    def test_baseline_keeps_original_input_and_schema(self):
        for task in load_tasks():
            prompt=baseline_prompt(task)
            self.assertIn(task['input']['prompt_or_description'],prompt)
            self.assertIn(json.dumps(task['schema'],ensure_ascii=False,indent=2),prompt)

    def test_failure_labels_distinct(self):
        class Error(Exception):pass
        for status,wanted in [('unsupported_schema','compiler_rejection'),('context_limit','context_exhaustion'),('reasoning_incomplete','reasoning_incomplete')]:
            e=Error('test');e.status=status
            self.assertEqual(classify_exception(e),wanted)
        self.assertEqual(classify_exception(Error('request_deadline')),'generation_deadline')
        self.assertEqual(classify_ours({'result':{'status':'error','phase':'strict_preparation'}}),'preparation_failure')

    def test_deadline_armed_at_first_model_call_not_setup(self):
        class Base:
            def __init__(self,*args,deadline,**kwargs):self.deadline=deadline;self.calls=[]
            def generate(self,*args,**kwargs):
                result={'output_ids':[1]};self.calls.append(result);return result
        cls=timed_session_class(SimpleNamespace(Session=Base))
        session=cls(generation_seconds=120)
        self.assertEqual(session.deadline,float('inf'))
        with patch('implementation.experiment1_gpu.time.monotonic',return_value=1000):
            session.generate([],5,phase='final')
        self.assertEqual(session.generation_started,1000)
        self.assertEqual(session.deadline,1120)
        with patch('implementation.experiment1_gpu.time.monotonic',return_value=1010):
            session.generate([],5,phase='final')
        self.assertEqual(session.deadline,1120)

    def test_compile_failure_is_recorded_without_aborting_runner(self):
        class Rejected(Exception):status='unsupported_schema'
        class Session:
            def __init__(self,*args,**kwargs):
                self.config={};self.calls=[];self.counters={};self.generation_started=None;self.eos={0}
            def measured_components(self):return {}
        def reject(*args,**kwargs):raise Rejected('unsupported feature')
        backend=SimpleNamespace(seed_phase=lambda seed:None,XGrammarEngine=reject)
        args=SimpleNamespace(model='test',seed=0)
        task=dict(id='S06',schema={},input={'prompt_or_description':'Generate JSON'})
        row=run_attempt(task,('xgrammar',None,False),SimpleNamespace(config=SimpleNamespace(vocab_size=2)),
                        None,None,args,backend,Session)
        self.assertEqual(row['status'],'compiler_rejection')
        self.assertEqual(row['generation_seconds'],0)
        self.assertEqual(row['generated_tokens'],0)

    def test_invalid_output_assertion_is_not_mislabeled_runtime_failure(self):
        self.assertEqual(classify_exception(AssertionError('SCHEMA_VIOLATING_SUCCESS')),'invalid_output')
