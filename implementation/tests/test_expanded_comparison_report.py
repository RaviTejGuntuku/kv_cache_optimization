"""Expanded reports preserve full denominators and validate frozen identities."""
import hashlib
import json
import unittest
from experiments.analysis.expanded_comparison_report import analyze, markdown, SYSTEMS


def schema_hash(schema):
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


class ExpandedComparisonTests(unittest.TestCase):
    def setUp(self):
        self.schema = {'type': 'integer', 'minimum': 1}
        self.manifest = json.dumps(dict(tasks=[
            dict(id=identity, schema=self.schema, schema_sha256=schema_hash(self.schema),
                 target_outcome='valid_task_completion' if identity == 'A' else 'UNSUPPORTED_COMBINATION')
            for identity in ['A', 'B']])).encode()

    def row(self, system='ours_local_masks', task='A', result=None, **kwargs):
        return dict(id=task, system=system, repetition=0, schema_sha256=schema_hash(self.schema),
                    result=result or dict(status='success', value=1), total_seconds=1.25, **kwargs)

    def report(self, rows, **kwargs):
        raw = dict(manifest_sha256=hashlib.sha256(self.manifest).hexdigest(), repetitions=1,
                   results=rows, **kwargs)
        return analyze(json.dumps(raw).encode(), self.manifest)

    def test_full_grid_and_missing_never_count_as_failure_or_success(self):
        result = self.report([self.row()])
        self.assertEqual((result['expected_rows'], result['observed_rows'], result['completed_rows']), (12, 1, 1))
        self.assertFalse(result['complete'])
        self.assertEqual(result['summary']['ours_local_masks']['valid'], 1)
        self.assertEqual(result['summary']['ours_local_masks']['missing'], 1)
        self.assertEqual(result['summary']['plain']['missing'], 2)
        self.assertEqual(result['summary']['plain']['no_document'], 0)
        self.assertIn('**PARTIAL:** 1/12', markdown(result))

    def test_actual_validation_overrides_claimed_flag_and_retains_errors(self):
        result = self.report([self.row(result=dict(status='success', value=0), schema_valid=True)])
        entry = result['rows'][0]
        self.assertEqual(entry['outcome'], 'invalid')
        self.assertTrue(entry['raw_validation_disagrees'])
        self.assertEqual(entry['validation_errors'][0]['keyword'], 'minimum')
        self.assertEqual(entry['value'], 0)

    def test_compile_rejection_even_expected_is_not_valid_completion(self):
        result = self.report([self.row(task='B', result=dict(status='error', code='UNSUPPORTED_COMBINATION'))])
        counts = result['summary']['ours_local_masks']
        self.assertEqual(counts['valid'], 0)
        self.assertEqual(counts['no_document'], 1)
        entry = next(r for r in result['rows'] if r['id'] == 'B' and r['system'] == 'ours_local_masks')
        self.assertEqual(entry['reason'], 'UNSUPPORTED_COMBINATION')

    def test_failure_stages_do_not_conflate_compile_and_generation(self):
        rows = [self.row(result=dict(status='error', code='UNSUPPORTED_COMBINATION')),
                self.row(system='xgrammar', result=dict(status='error', message='TOKEN_LIMIT_EXCEEDED')),
                self.row(system='jsonformer', result=dict(status='error', message='Unsupported schema type: integer'),
                         metadata={'output_tokens': 12})]
        report = self.report(rows)
        observed = {r['system']:r for r in report['rows'] if r['id']=='A'}
        self.assertEqual(observed['ours_local_masks']['failure_kind'], 'compile_rejection')
        self.assertEqual(observed['xgrammar']['failure_kind'], 'token_limit')
        self.assertEqual(observed['jsonformer']['failure_kind'], 'runtime_unsupported_type')
        self.assertTrue(observed['jsonformer']['model_work_before_error'])
        self.assertIn('Failure stages', markdown(report))

    def test_incomplete_and_partial_wire_are_distinguished(self):
        row = self.row(partial_wire='{"x":')
        row.pop('result')
        result = self.report([row])
        self.assertEqual(result['completed_rows'], 0)
        self.assertEqual(result['summary']['ours_local_masks']['incomplete'], 1)
        self.assertEqual(result['rows'][0]['partial_wire'], '{"x":')

    def test_complete_all_methods_includes_six_columns(self):
        result = self.report([self.row(system=s, task=t) for t in ['A', 'B'] for s in SYSTEMS])
        self.assertTrue(result['complete'])
        self.assertEqual(result['completed_rows'], 12)
        self.assertTrue(all(c['valid'] == 2 for c in result['summary'].values()))
        self.assertIn('jsonformer', markdown(result))

    def test_duplicate_unknown_wrong_schema_and_nonzero_repetition_rejected(self):
        cases = [[self.row(), self.row()], [dict(self.row(), system='unknown')],
                 [dict(self.row(), id='unknown')], [dict(self.row(), schema_sha256='wrong')],
                 [dict(self.row(), repetition=1)], [self.row(result=dict(status='success'))]]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.report(rows)

    def test_manifest_identity_and_internal_schema_hash_are_checked(self):
        raw = dict(manifest_sha256='wrong', results=[])
        with self.assertRaisesRegex(ValueError, 'Manifest hash'):
            analyze(json.dumps(raw).encode(), self.manifest)
        manifest = json.loads(self.manifest)
        manifest['tasks'][0]['schema']['minimum'] = 2
        self.manifest = json.dumps(manifest).encode()
        with self.assertRaisesRegex(ValueError, 'Manifest schema hash'):
            self.report([])

    def test_reports_source_hash_and_effective_metadata(self):
        result = self.report([], model='test-model', generation_limits={'document_tokens': 8192})
        self.assertEqual(result['manifest_sha256'], hashlib.sha256(self.manifest).hexdigest())
        self.assertEqual(len(result['raw_sha256']), 64)
        self.assertEqual(result['metadata']['model'], 'test-model')
        self.assertEqual(result['metadata']['generation_limits']['document_tokens'], 8192)


if __name__ == '__main__':
    unittest.main()
