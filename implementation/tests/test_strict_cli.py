"""Standalone strict defaults, source preservation, and compile-only boundaries."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from implementation import sequential_run as cli


class StrictCli(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_cli(self, schema, *extra):
        path = self.root / 'schema.json'
        path.write_text(json.dumps(schema))
        output = self.root / 'result.json'
        args = ['sequential_run', '--schema', str(path), '--task', 'Extract the requested data',
                '--output', str(output), '--compile-only', *extra]
        with patch('sys.argv', args), contextlib.redirect_stdout(io.StringIO()):
            cli.main()
        return json.loads(output.read_text())

    def test_default_strict_compile_only_has_no_tokenizer_claim(self):
        result = self.run_cli({'type': 'array', 'items': {'enum': ['a', 'b']}})
        self.assertEqual(result['status'], 'compiled', result)
        self.assertTrue(result['strict_preparation'])
        self.assertIsNone(result['answer_tokens'])
        self.assertFalse(result['tokenizer_linked'])
        self.assertNotIn('maxItems', result['effective_generation_schema'])
        self.assertEqual(result['completion_certificate']['bound_kind'], 'derived-not-shared-answer-budget')

    def test_original_schema_preserved_for_validation_and_prompts(self):
        schema = {'type': 'array', 'items': {'type': 'string'}}
        prepared = cli.prepare_strict_source(schema, 'Extract words')
        self.assertEqual(prepared['case']['schema'], schema)
        self.assertNotIn('maxItems', schema)
        self.assertEqual(prepared['case']['effective_generation_schema'], schema)
        # AOT linking consumes the original unpruned artifact, not a second
        # compilation filtered by the derived document bound.
        self.assertIsNone(prepared['compiled']['artifact']['max_output_bytes'])
        self.assertEqual(prepared['compiled']['artifact']['compilation_mode'], 'schema_preserving')
        self.assertEqual(prepared['case']['max_output_bytes'],
                         prepared['completion_certificate']['max_document_bytes'])
        self.assertGreater(prepared['case']['max_output_bytes'], 0)

    def test_large_finite_alternative_is_not_pruned_by_legacy_document_limit(self):
        schema = {'enum': ['short', 'x' * 40000]}
        prepared = cli.prepare_strict_source(schema, 'Select the appropriate value')
        self.assertEqual(prepared['compiled']['status'], 'compiled', prepared)
        self.assertEqual(prepared['completion_certificate']['max_document_bytes'], 40002)
        self.assertEqual(prepared['compiled']['artifact']['plan']['values'], schema['enum'])

    def test_distinct_string_defaults_precede_capacity_construction(self):
        prepared = cli.prepare_strict_source(
            {'type': 'array', 'items': {'type': 'string'}, 'uniqueItems': True}, 'Choose distinct names')
        self.assertEqual(prepared['compiled']['status'], 'compiled', prepared)
        plan = prepared['compiled']['artifact']['plan']
        self.assertEqual(plan['op'], 'distinct_array')
        self.assertEqual(plan['max_items'], 16)
        self.assertEqual(plan['item']['max_bytes'], 256)
        self.assertEqual(len(plan['capacity_by_length']), 257)
        self.assertEqual(len(plan['cost_by_count']), 17)

    def test_explicit_distinct_limits_override_defaults(self):
        prepared = cli.prepare_strict_source(
            {'type': 'array', 'maxItems': 20, 'items': {'type': 'string', 'maxLength': 100},
             'uniqueItems': True}, 'Choose distinct labels')
        self.assertEqual(prepared['compiled']['status'], 'compiled', prepared)
        plan = prepared['compiled']['artifact']['plan']
        self.assertEqual(plan['max_items'], 20)
        self.assertGreater(plan['item']['max_bytes'], 256)
        self.assertEqual(len(plan['capacity_by_length']), plan['item']['max_bytes'] + 1)

    def test_certificate_rejects_policy_mismatch_with_lowered_defaults(self):
        prepared = cli.prepare_strict_source(
            {'type': 'array', 'items': {'type': 'string'}, 'uniqueItems': True}, 'Choose names')
        artifact = prepared['compiled']['artifact']
        self.assertEqual(artifact['completion_lowering_limits'],
                         {'max_value_bytes': 256, 'max_items': 16,
                          'max_properties': 16, 'max_key_bytes': 128})
        self.assertEqual(prepared['case']['generation_limits'],
                         dict(artifact['completion_lowering_limits'], max_recursive_calls=128))
        self.assertEqual(prepared['completion_certificate']['lowering_limits'], artifact['completion_lowering_limits'])
        with self.assertRaisesRegex(cli.CompletionUncertified, 'differs from compiler-local'):
            cli.certify_artifact(artifact, {'max_items': 3})
        with self.assertRaisesRegex(cli.CompletionUncertified, 'Recursive-call policy'):
            cli.certify_artifact(artifact, {'max_recursive_calls': 3})

    def test_required_item_minimum_raises_fallback_and_compiles(self):
        prepared = cli.prepare_strict_source(
            {'type': 'array', 'minItems': 17, 'items': {'const': 1}}, 'Choose values')
        self.assertEqual(prepared['compiled']['status'], 'compiled', prepared)
        self.assertNotIn('preparation_error', prepared)
        plan = prepared['compiled']['artifact']['plan']
        self.assertEqual(plan['min_items'], 17)
        self.assertGreaterEqual(plan['max_items'], 17)
        self.assertEqual(prepared['completion_certificate']['max_document_bytes'], 35)
        self.assertNotIn('maxItems', prepared['case']['effective_generation_schema'])

    def test_legacy_optout_retains_old_budget(self):
        result = self.run_cli({'const': 1}, '--legacy-budgets')
        self.assertEqual(result['status'], 'compiled', result)
        self.assertFalse(result['strict_preparation'])
        self.assertEqual(result['answer_tokens'], 16384)
        self.assertNotIn('completion_certificate', result)

    def test_unrestricted_json_has_bounded_certificate_without_tokenizer_claim(self):
        result = self.run_cli(True)
        self.assertEqual(result['status'], 'compiled', result)
        self.assertTrue(result['effective_generation_schema'])
        self.assertEqual(result['completion_certificate']['policy']['max_json_depth'], 3)
        self.assertGreater(result['completion_certificate']['max_document_bytes'], 0)
        self.assertGreater(result['completion_certificate']['max_holes'], 0)
        self.assertFalse(result['tokenizer_linked'])

    def test_pruned_alternative_rejected_before_certification(self):
        response = {'status': 'compiled', 'artifact': {},
                    'compilation_limit_failures': [{'path': '#/anyOf/1', 'message': 'too large'}]}
        with patch.object(cli, 'compile_schema', return_value=response), \
             patch.object(cli, 'certify_artifact') as certify:
            prepared = cli.prepare_strict_source({'const': 1}, 'task')
        certify.assert_not_called()
        self.assertIs(prepared['compiled'], response)
        self.assertEqual(prepared['compiled']['status'], 'compiled')
        self.assertEqual(prepared['preparation_error']['code'], 'COMPLETION_UNCERTIFIED')
        self.assertEqual(prepared['preparation_error']['phase'], 'static_completion_certification')
        self.assertNotIn('completion_certificate', prepared)

    def test_strict_rejects_aggregate_budget_instead_of_ignoring_it(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            self.run_cli({'const': 1}, '--answer-tokens', '12')
        self.assertEqual(raised.exception.code, 2)
        self.assertFalse((self.root / 'result.json').exists())


if __name__ == '__main__':
    unittest.main()
