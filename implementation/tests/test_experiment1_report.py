import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[2] / 'experiments/analysis/experiment1_report.py'
spec = importlib.util.spec_from_file_location('experiment1_report', MODULE)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class ReportTests(unittest.TestCase):
    def fixture(self, root):
        source = root / 'source'; source.mkdir(); (source/'attempts').mkdir()
        (source/'manifest.json').write_text(json.dumps({'caps':{f'T{i}':120 for i in range(12)},'seed':0}))
        return source

    def add(self, source, task, system, status='valid_completion', valid=True, seconds=10, mask=2):
        a=dict(id=task,system=system,mask_mode=mask,reasoning=False,seed=0,status=status,
               schema_valid=valid,schema={'type':'string'},original_input={'context':'source'},output='"ok"',
               setup_seconds=1,generation_seconds=seconds-1,end_to_end_seconds=seconds,
               calls=[{'input_ids':[1,2],'output_ids':[3],'input_text':'exact prompt','text':'exact answer'}])
        (source/'attempts'/f'{task}-{system}-{mask}.json').write_text(json.dumps(a))

    def test_partial_denominators_and_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=self.fixture(root)
            self.add(source,'T0','ours',seconds=5)
            self.add(source,'T0','xgrammar',seconds=10)
            self.add(source,'T1','xgrammar',status='generation_deadline',valid=False,seconds=120)
            result=report.generate_report(source,root/'out',graphs=False)
            self.assertEqual((result['observed'],result['pending'],result['complete']),(3,141,False))
            g=next(g for g in result['primary']['groups'] if g['method']=='xgrammar')
            self.assertEqual((g['valid'],g['observed'],g['pending'],g['valid_rate_observed']),(1,2,10,.5))
            self.assertEqual(result['paired_valid_latency_ratios'][0]['ratio'],.5)
            detail=json.loads((root/'out'/result['rows'][0]['detail']).read_text())
            self.assertEqual(detail['calls'][0]['input_text'],'exact prompt')
            self.assertNotIn('input_ids',detail['calls'][0])
            self.assertIsNone(result['rows'][0]['semantic_score'])

    def test_optimized_cohort_includes_baselines_but_rejects_reasoning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=self.fixture(root);self.add(source,'T0','xgrammar')
            result=report.generate_report(source,root/'out',expected=72,cohort='optimized',graphs=False)
            self.assertEqual(result['methods'],list(report.METHODS))
            self.assertEqual(result['reasoning_settings'],[False])
            self.assertEqual((result['observed'],result['pending']),(1,71))
            self.assertTrue(all(g['expected']==12 for g in result['groups']))
            original=next((source/'attempts').glob('*.json'))
            a=json.loads(original.read_text());a['reasoning']=True;original.write_text(json.dumps(a))
            with self.assertRaisesRegex(ValueError,'Unexpected evaluation'):
                report.generate_report(source,root/'out',expected=72,cohort='optimized',graphs=False)

    def test_outcome_taxonomy_uses_raw_evidence(self):
        cases=[
            ({'status':'invalid_output','validation_errors':[{'keyword':'type','message':'wrong type'}]},'schema_violation'),
            ({'status':'invalid_output','validation_errors':["Expecting ',' delimiter"]},'invalid_json'),
            ({'status':'invalid_output'},'invalid_output'),
            ({'status':'runtime_failure','generation':{'result':{'code':'MODEL_OUTPUT_INVALID'}}},'invalid_hole_answer'),
            ({'status':'runtime_failure','error':'worker failed'},'runtime_failure'),
            ({'status':'answer_exhaustion'},'hole_allowance_exhausted'),
            ({'status':'generation_deadline','calls':[{'phase':'reasoning'}]},'reasoning_deadline'),
            ({'status':'generation_deadline','calls':[{'phase':'final','text':'    '}]},'final_deadline'),
            ({'status':'generation_deadline'},'generation_deadline'),
            ({'status':'compiler_rejection'},'compiler_rejection'),
        ]
        for raw,expected in cases:
            with self.subTest(raw=raw):self.assertEqual(report.classify_outcome(raw),expected)
        groups=report.outcome_counts([{'method':'ours-mask0','reasoning':True,'outcome':'hole_allowance_exhausted'}],['ours-mask0','ours-mask2'],True,12)
        self.assertEqual(groups[0]['counts'],{'hole_allowance_exhausted':1,'pending':11})
        self.assertEqual(groups[1]['counts'],{'pending':12})

    def test_completion_curve_preserves_failed_denominator_and_zero_groups(self):
        rows=[{'valid':True,'end_to_end_seconds':4}, {'valid':False,'end_to_end_seconds':20}]
        self.assertEqual(report.completion_curve(rows,20),([0,4,20],[0,.5,.5]))
        self.assertEqual(report.completion_curve(rows[1:],20),([0,20],[0,0]))

    def test_duplicate_identity_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=self.fixture(root);self.add(source,'T0','ours')
            original=next((source/'attempts').glob('*.json'))
            (source/'attempts'/'duplicate.json').write_text(original.read_text())
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                report.generate_report(source,root/'out',graphs=False)
