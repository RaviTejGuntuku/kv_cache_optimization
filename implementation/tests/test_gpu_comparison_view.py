import unittest
from benchmarking.grammar_headroom.gpu_comparison_view import overview,detail,raw_rows

class ComparisonWebsiteTests(unittest.TestCase):
    def test_frozen_suite_and_scored_jsonformer_only(self):
        report=overview()
        self.assertEqual(len(report['tasks']),30)
        self.assertEqual(len(raw_rows()),180)
        for (task,system),row in raw_rows().items():
            if system=='jsonformer':self.assertTrue(row['artifact'].startswith('jsonformer-capped-'))
        self.assertEqual(report['summary']['ours_local_masks']['valid'],25)
        self.assertEqual(report['summary']['jsonformer']['valid'],5)

    def test_old_failure_suite_is_not_claimed_as_rerun(self):
        history=overview()['history']
        self.assertEqual(len(history['original']),44)
        self.assertEqual(history['schema_overlap'],0)
        self.assertEqual(history['failure_schemas'],37)
        self.assertEqual({r['id'] for r in history['diagnostic'] if r['latest_task']},{'S01','S05'})

    def test_task_link_resolves_original_schema_and_actual_output(self):
        report=detail('D17')
        self.assertIn('Recursive',report['display_title'])
        rows={r['system']:r for r in report['results']}
        self.assertTrue(rows['ours_local_masks']['schema_valid'])
        self.assertEqual(rows['xgrammar']['result']['message'],'TOKEN_LIMIT_EXCEEDED')
        self.assertIn('2048',str(rows['xgrammar']['metadata']['output_tokens']))
        with self.assertRaises(ValueError):detail('../../not-a-task')
