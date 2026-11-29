import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from benchmarking.grammar_headroom.journal import Journal, condition_id
from benchmarking.grammar_headroom.prepare_followup_retries import prepare
from benchmarking.grammar_headroom.stream_analyze import analyze


class RetryTests(unittest.TestCase):
    def test_fair_order_preserves_cells_and_pairs(self):
        from benchmarking.grammar_headroom.fair_followup import fair_conditions
        cells=[dict(task_id=t,engine=e) for t in ['jsb-easy-a','jsb-easy-b','sb-complex-a','bfcl-parallel_1'] for e in ['none','xgrammar']]
        reordered=fair_conditions(cells)
        self.assertCountEqual(reordered,cells)
        self.assertEqual([c['task_id'] for c in reordered[::2]],['jsb-easy-a','sb-complex-a','bfcl-parallel_1','jsb-easy-b'])

    def test_retry_budget_provenance_and_original_denominator(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);journal=Journal(root/'main_batch/attempts')
            condition=dict(task_id='t',model=dict(id='m',revision='r'),case_seconds=120,policy='full_kv')
            first=journal.start(condition).finish([1],'time_limit')
            other=dict(condition,task_id='done')
            journal.start(other).finish([2],'complete')
            original_bytes=(journal.root/first['attempt_id']/'final.json').read_bytes()
            plan=root/'plans/retry.json'
            self.assertEqual(prepare(root,plan),1)
            manifest=json.loads((plan.parent/'retry-model-0-0.json').read_text())
            retry_condition=manifest['conditions'][0]
            self.assertEqual(retry_condition['case_seconds'],240)
            self.assertEqual(manifest['retry_of_by_condition'][condition_id(retry_condition)],first['attempt_id'])
            Journal(root/'retry_model_0/attempts').start(retry_condition,retry_of=first['attempt_id']).finish([1,2],'complete')
            with patch('benchmarking.grammar_headroom.stream_analyze.load_checker',return_value=(None,None)),patch('benchmarking.grammar_headroom.stream_analyze.score',side_effect=lambda r,*_:dict(success=r['completion']=='complete')):
                result=analyze(root,{'t':dict(benchmark='test',prompt=''), 'done':dict(benchmark='test',prompt='')},root)
            self.assertEqual(result['finalized_conditions'],2)
            self.assertEqual(result['original_successes'],1)
            self.assertEqual(result['latest_successes'],2)
            self.assertEqual((journal.root/first['attempt_id']/'final.json').read_bytes(),original_bytes)
            self.assertEqual(prepare(root,root/'plans/second.json'),0)
            with self.assertRaises(ValueError):prepare(root,plan)


if __name__=='__main__':unittest.main()
