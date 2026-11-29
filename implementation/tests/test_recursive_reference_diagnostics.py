"""Progress, bounded feasibility, and unsupported same-instance cycles differ."""
import json
import unittest
from implementation.tests import test_finite as finite


class RecursiveReferenceDiagnostics(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def test_same_instance_cycles_are_distinguished(self):
        for schema in [{'$ref': '#'},
                       {'if': {'$ref': '#'}, 'then': {'const': True}},
                       {'$defs': {'a': {'$ref': '#/$defs/b'},
                                  'b': {'$ref': '#/$defs/a'}}, '$ref': '#/$defs/a'}]:
            result = self.compile(schema)
            self.assertEqual(result['code'], 'CONSTRUCTION_UNAVAILABLE')
            self.assertIn('Same-instance reference cycle', result['message'])

    def test_structural_progress_is_not_claimed_as_productivity(self):
        for required in [[], ['next']]:
            schema = {'type': 'object', 'properties': {'next': {'$ref': '#'}},
                      'required': required}
            result = self.compile(schema)
            if required:
                self.assertEqual(result['code'], 'NO_INSTANCE_WITHIN_LIMITS')
            else:
                self.assertEqual(result['status'], 'compiled')

    def test_original_d17_diagnostic_preserves_schema(self):
        manifest = json.loads((finite.ROOT.parent/'docs/development_suite/manifest.json').read_text())
        case = next(case for case in manifest['cases'] if case['case_id'] == 'D17')
        result = self.compile(case['schema'])
        self.assertEqual(result['status'], 'compiled')
        self.assertEqual(result['artifact']['source_schema'], case['schema'])
        self.assertGreater(len(result['artifact']['procedures']), 0)
