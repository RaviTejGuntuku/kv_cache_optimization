import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.analysis.optimization_semantic_report import (
    build_report, check_identity, digest, evaluate, totals, transition, write_report,
)
from experiments.analysis.targeted60_adjudication import output_hash


class SemanticReportTests(unittest.TestCase):
    def setUp(self):
        self.task = dict(id='a', schema={'type': 'integer'}, input='Give 1')
        self.row = dict(id='a', system='ours', schema=self.task['schema'],
                        original_input='Give 1', output='1', schema_valid=True,
                        status='valid_completion', generation_ran=True)
        self.scorer = lambda task, value: dict(status='semantic_pass', passed=True)

    def test_identity(self):
        manifest = dict(model='m', revision='r', task_manifest_sha256='h', reasoning=False)
        self.assertEqual(check_identity(manifest, 'h'), ('m', 'r'))
        for expected in [('other', 'r'), ('m', 'other')]:
            with self.assertRaises(ValueError):
                check_identity(manifest, 'h', expected)
        with self.assertRaises(ValueError):
            check_identity(manifest, 'different')

    def test_schema_and_semantics_independent(self):
        row = {**self.row, 'schema_valid': False, 'status': 'schema_invalid'}
        result = evaluate(row, self.task, [], self.scorer)
        self.assertEqual((result['schema'], result['semantic']), ('fail', 'pass'))

    def test_manual_exact_payload_only(self):
        review = dict(task='a', system='ours', output_sha256=output_hash('1'), status='semantic_fail')
        self.assertEqual(evaluate(self.row, self.task, [review], self.scorer)['semantic'], 'fail')
        changed = {**self.row, 'output': '1.0'}
        self.assertEqual(evaluate(changed, self.task, [review], self.scorer)['semantic'], 'pass')
        wrong_system = {**review, 'system': 'llguidance'}
        self.assertEqual(evaluate(self.row, self.task, [wrong_system], self.scorer)['semantic'], 'pass')
        with self.assertRaises(ValueError):
            evaluate(self.row, self.task, [review, {**review, 'status': 'semantic_pass'}], self.scorer)

    def test_mismatched_schema_or_input(self):
        for change in [dict(schema={'type': 'string'}), dict(original_input='Other task')]:
            with self.assertRaises(ValueError):
                evaluate({**self.row, **change}, self.task, [], self.scorer)

    def test_missing_and_unparseable_are_not_factual_failures(self):
        rejection = dict(id='a', system='ours', status='compiler_rejection', generation_ran=False)
        r = evaluate(rejection, self.task, [], self.scorer)
        self.assertEqual(r['semantic'], 'unavailable')
        self.assertEqual(totals([r], 2)['compiler_rejections'], 1)
        self.assertEqual(totals([r], 2)['pending'], 1)
        r = evaluate({**self.row, 'output': '```json\n1\n```'}, self.task, [], self.scorer)
        self.assertEqual(r['semantic'], 'needs_review')
        self.assertEqual(r['parse_status'], 'unparseable')

    def test_transitions(self):
        self.assertEqual(transition('fail', 'pass'), 'repaired')
        self.assertEqual(transition('pass', 'fail'), 'regressed')
        self.assertEqual(transition('fail', 'fail'), 'persistent_failure')
        self.assertEqual(transition('pass', 'pass'), 'stable_pass')
        self.assertEqual(transition('unavailable', 'pass'), 'not_comparable')

    def test_frozen_audit_primary_and_all_cells_sensitivity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tasks = root / 'tasks.json'
            tasks.write_text(json.dumps({'tasks': [self.task]}))
            manifest = dict(model='m', revision='r', reasoning=False, tasks=['a'],
                            task_manifest_sha256=hashlib.sha256(tasks.read_bytes()).hexdigest())
            new = root / 'new'
            (new / 'evaluations').mkdir(parents=True)
            (new / 'manifest.json').write_text(json.dumps(manifest))
            history = root / 'old'
            shard = history / 'shard-0'
            shard.mkdir(parents=True)
            (shard / 'manifest.json').write_text(json.dumps(manifest))
            for rep, condition, valid in [(0, 'cold', True), (2, 'resident', False)]:
                folder = shard / f'rep-{rep}' / 'evaluations'
                folder.mkdir(parents=True)
                row = {**self.row, 'repetition': rep, 'condition': condition, 'schema_valid': valid,
                       'timing': {'generation_seconds': 99999}}
                (folder / 'a.json').write_text(json.dumps(row))
            # Missing new data is pending, never invented as failure.
            with patch('experiments.analysis.optimization_semantic_report.evaluate',
                       side_effect=lambda row, task, reviews: evaluate(row, task, reviews, self.scorer)):
                report = build_report(new, history, tasks, root / 'no-reviews.json')
            self.assertEqual(report['current']['pending'], 1)
            self.assertEqual(report['historical']['ours']['schema'], {'fail': 1})
            self.assertEqual(report['historical_sensitivity'][0]['observed'], 2)
            self.assertNotIn('generation_seconds', json.dumps(report))
            self.assertTrue(all(r['schema_transition'] == 'missing_cell' for r in report['comparisons']))
            write_report(report, new / 'report', new, history, tasks)
            payload = json.loads((new / 'report/tasks/a.json').read_text())
            self.assertEqual(len(payload['records']), 1)
            self.assertEqual(payload['records'][0]['cohort'], 'historical')
            self.assertEqual(payload['records'][0]['output'], '1')
            self.assertNotIn('timing', payload['records'][0])
            self.assertTrue((new / 'report/summary.json').exists())
            with self.assertRaises(ValueError):
                write_report(report, new / 'evaluations', new, history, tasks)


if __name__ == '__main__':
    unittest.main()
