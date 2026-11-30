"""Cohort isolation and partial-result presentation; no server/GPU required."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarking.grammar_headroom.serve_followup import OPTIMIZATION_COHORTS, optimization_report_path


PAGE = Path('tools/grammar_headroom_viewer/optimization-original60.html')


class SemanticQuestionWebsiteTests(unittest.TestCase):
    def test_cohort_roots_preserve_historical_runs(self):
        self.assertEqual(OPTIMIZATION_COHORTS, {
            'initial':'20261129_original60_json_stream',
            'boundary_v2':'20261129_original60_boundary_v2',
            'prompt_v3':'20261129_original60_prompt_v3',
            'semantic_questions':'20261129_original60_semantic_questions',
            'semantic_maps':'20261129_original60_semantic_maps',
            'semantic_questions_pilot':'20261129_original60_semantic_questions_pilot',
        })

    def test_routes_select_only_requested_cohort_and_contain_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve()
            with patch('benchmarking.grammar_headroom.serve_followup.Path',
                       side_effect=lambda p:root/p):
                for cohort, name in OPTIMIZATION_COHORTS.items():
                    folder=root/'experiments/results'/name/'report'
                    (folder/'tasks').mkdir(parents=True)
                    (folder/'comparison.json').write_text('{}')
                    (folder/'tasks/M-eval-052.json').write_text('{}')
                    self.assertEqual(optimization_report_path(cohort,'comparison.json'),folder/'comparison.json')
                    self.assertEqual(optimization_report_path(cohort,'tasks/M-eval-052.json'),folder/'tasks/M-eval-052.json')
                self.assertIsNone(optimization_report_path('semantic_questions','../../20261129_original60_json_stream/report/comparison.json'))
                self.assertIsNone(optimization_report_path('unknown','comparison.json'))
                self.assertIsNone(optimization_report_path('semantic_questions','missing.json'))

    def test_page_identifies_protocol_and_partial_denominators(self):
        page=PAGE.read_text()
        self.assertIn('value="semantic_questions"',page)
        self.assertIn('semantic-questions-v1',page)
        self.assertNotIn('source snapshot 4eb8ee2b8',page)
        self.assertIn('value="semantic_questions_pilot"',page)
        self.assertIn('value="semantic_maps"',page)
        self.assertIn('Complete scalar dictionaries · reasoning off · no retries',page)
        self.assertIn('source-review decisions apply only to exact matching outputs',page)
        self.assertIn('Instrumentation-failed pilot · stopped early · not primary',page)
        self.assertIn('reasoning off · no retries',page)
        self.assertIn('these are not final accuracy results',page)
        self.assertIn("data.current.observed} / ${data.current.scheduled}",page)
        self.assertIn('Conversation before this question',page)
        self.assertIn("'?cohort='+encodeURIComponent($('cohort').value)",page)


if __name__=='__main__':unittest.main()
