import unittest
from experiments.analysis.feature60_outcome_plots import counts,task_latencies,outcome

class OutcomePlotTests(unittest.TestCase):
    def report(self):
        row=dict(id='a',system='unconstrained',condition='uncached',repetition=0,status='schema_invalid',schema=False,semantic=True,timing={'output_latency_seconds':2})
        return dict(manifest=dict(tasks=['a','b'],systems=['ours','xgrammar_ordered','unconstrained'],repetitions=1),rows=[row])

    def test_uncached_reference_not_extra_execution(self):
        report=self.report()
        self.assertEqual(counts(report,'unconstrained','cold'),counts(report,'unconstrained','resident'))
        self.assertEqual(counts(report,'unconstrained','cold')['pending'],1)
        self.assertEqual(len(report['rows']),1)
        self.assertEqual(counts(report,'unconstrained','resident',True)['pass'],1)
        self.assertEqual(counts(report,'ours','resident')['pending'],2)

    def test_refusal_is_not_valid_or_semantic_failure(self):
        report=self.report();row=report['rows'][0]
        row.update(status='execution_configuration_rejection',semantic=None)
        self.assertEqual(outcome(row),'configuration')
        self.assertEqual(counts(report,'unconstrained','cold',True)['no_document'],1)
        self.assertEqual(counts(report,'unconstrained','cold')['configuration'],1)

    def test_missing_timing_not_zero_invalid_not_valid(self):
        report=self.report();data=task_latencies(report,'cold')
        self.assertEqual(data[0]['seconds'],2)
        self.assertFalse(data[0]['valid'])
        report['rows'][0]['timing']={}
        self.assertIsNone(task_latencies(report,'resident')[0]['seconds'])

    def test_live_build_keeps_separate_routes_and_partial_denominators(self):
        import json,tempfile
        from pathlib import Path
        from experiments.analysis.feature60_report import build
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);d=root/'main'/'qwen8';p=d/'rep-0'/'evaluations';p.mkdir(parents=True)
            manifest=dict(protocol='feature60-short-context-v1',model='Qwen/Qwen3-8B',tasks=['a','b'],systems=['ours','xgrammar_ordered','unconstrained'],repetitions=1)
            (d/'manifest.json').write_text(json.dumps(manifest))
            row=dict(id='a',system='unconstrained',model=manifest['model'],condition='uncached',repetition=0,status='schema_invalid',schema_valid=False,semantic_score=dict(passed=True),timing={'output_latency_seconds':2})
            (p/'a.json').write_text(json.dumps(row))
            reports=build(root,live=True)
            html=(root/'report'/'index.html').read_text()
            self.assertIn('/feature60-live-report/all-models-schema-stacked-resident.png',html)
            self.assertIn('same uncached reference',html)
            self.assertIn('Previous completed study',html)
            self.assertNotIn('Latest completed 60-task study',html)
            self.assertEqual(len(reports[0]['rows']),1)

if __name__=='__main__':unittest.main()
