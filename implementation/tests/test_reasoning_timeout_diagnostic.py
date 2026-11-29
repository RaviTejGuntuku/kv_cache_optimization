import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from implementation.reasoning_timeout_diagnostic import (freeze_selection,remaining_seconds,
    override_cap,threshold_observations,Checkpoints,diagnostic_session_class)


class ReasoningTimeoutDiagnosticTests(unittest.TestCase):
    def test_selection_excludes_reasoning_off_and_other_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'attempts').mkdir()
            rows=[(True,'generation_deadline'),(False,'generation_deadline'),
                  (True,'context_exhaustion'),(True,'invalid_output'),(True,'valid_completion')]
            expected=[]
            for i,(reason,status) in enumerate(rows):
                name='cell'+str(i);expected.append(name)
                (root/'attempts'/(name+'.json')).write_text(json.dumps(dict(id='T01',system='ours',mask_mode=2,
                    reasoning=reason,status=status,seed=93,generation_cap_seconds=120)))
            selected=freeze_selection(root,expected)
            self.assertEqual(len(selected),1)
            self.assertEqual(selected[0]['cell_id'],'cell0')
            self.assertEqual(selected[0]['seed'],93)
            self.assertEqual(selected[0]['original_generation_cap_seconds'],120)
            self.assertEqual(len(selected[0]['original_attempt_sha256']),64)
            with self.assertRaisesRegex(ValueError,'incomplete'):
                freeze_selection(root,expected+['missing'])

    def test_operational_cap_and_scoped_override(self):
        self.assertEqual(remaining_seconds(1000,now=800),140)
        self.assertEqual(remaining_seconds(1000,now=950),0)
        original=SimpleNamespace(CAPS={'T01':120},SAMPLING={'temperature':.6})
        with self.assertRaisesRegex(RuntimeError,'test'):
            with override_cap(original,'T01',1400):
                self.assertEqual(original.CAPS['T01'],1400)
                self.assertEqual(original.SAMPLING,{'temperature':.6})
                raise RuntimeError('test')
        self.assertEqual(original.CAPS['T01'],120)

    def test_censored_trace_does_not_claim_later_observation(self):
        rows=threshold_observations(dict(status='operational_censor',generation_seconds=400))
        self.assertEqual([r['observed'] for r in rows],[True,True,False,False])
        self.assertTrue(all(not r['valid_completion_by_threshold'] for r in rows))
        rows=threshold_observations(dict(status='valid_completion',generation_seconds=400))
        self.assertEqual([r['valid_completion_by_threshold'] for r in rows],[False,False,True,True])

    def test_checkpoint_exact_deltas_and_single_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.jsonl'
            checkpoints=Checkpoints(path)
            session=SimpleNamespace(calls=[{}],generation_started=0)
            snapshots=[dict(input_ids=[1,2],input_text='prompt',output_ids=[3,4],phase='reasoning'),
                       dict(input_ids=[1,2],input_text='prompt',output_ids=[3,4,5],phase='reasoning')]
            for snapshot in snapshots:checkpoints.save(session,snapshot)
            checkpoints.close()
            records=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(records[0]['input_ids'],[1,2])
            self.assertNotIn('input_ids',records[1])
            self.assertEqual([t for r in records for t in r['output_ids_delta']],[3,4,5])

    def test_setup_cannot_extend_session_and_answer_budget_unchanged(self):
        class Base:
            def __init__(self,*args,generation_seconds,checkpoint,**kwargs):
                self.generation_limit=generation_seconds;self.generation_started=None
                self.calls=[];self.deadline=float('inf')
            def generate(self,ids,budget,*,phase,engine=None,boundary=None):
                self.budget=budget
                self.generation_started=100
                self.deadline=100+self.generation_limit
                self.calls.append(dict(input_ids=ids,output_ids=[7],phase=phase))
                return self.calls[-1]
        checkpoints=SimpleNamespace(save=lambda *args:None)
        cls=diagnostic_session_class(SimpleNamespace(timed_session_class=lambda backend:Base),None,1000,checkpoints,[])
        session=cls(generation_seconds=900)
        with patch('implementation.reasoning_timeout_diagnostic.time.time',return_value=800), \
             patch('implementation.reasoning_timeout_diagnostic.time.monotonic',return_value=100):
            session.generate([1],37,phase='final')
        self.assertEqual(session.generation_limit,140)
        self.assertEqual(session.budget,37)
        self.assertEqual(session.deadline,240)
