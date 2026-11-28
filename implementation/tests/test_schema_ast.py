"""Public-pipeline regressions for decoded schema/instance boundaries."""
import unittest
from implementation.tests import test_finite as finite


class SchemaAstTests(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def test_instance_payloads_are_opaque(self):
        # These are instance values, not subschemas or unsupported references.
        result = self.compile({'const': {'$dynamicRef': '#node', 'items': []}})
        self.assertEqual(self.call(finite.RUNTIME, result['artifact'], [])['value'],
                         {'$dynamicRef': '#node', 'items': []})
        schema = {'type': 'boolean', 'default': {'type': 'invalid', 'enum': 42},
                  'examples': [{'items': []}], 'description': 'ordinary metadata'}
        self.assertEqual(self.compile(schema)['artifact']['plan']['values'], [False, True])

    def test_missing_null_and_false_remain_distinct(self):
        self.assertEqual(self.compile({'const': None})['artifact']['plan']['values'], [None])
        self.assertEqual(self.compile({'enum': []})['code'], 'UNSATISFIABLE_SCHEMA')
        self.assertEqual(self.compile(False)['code'], 'UNSATISFIABLE_SCHEMA')
        self.assertEqual(self.compile(True)['artifact']['plan']['op'], 'json')
        self.assertEqual(self.compile({'const': False})['artifact']['plan']['values'], [False])

    def test_normalization_preserves_the_domain_and_option_order(self):
        result = self.compile({'enum': ['b', 'a', 'b', None, None]})
        self.assertEqual(result['artifact']['plan']['values'], ['b', 'a', None])
        result = self.compile({'type': ['integer', 'number', 'null']})
        branches = result['artifact']['plan']['branches']
        self.assertEqual([branch['option']['type'] for branch in branches], ['number', 'null'])

    def test_dead_conditional_branch_still_has_to_be_a_schema(self):
        schema = {'type': 'object', 'properties': {'flag': {'const': True}},
                  'required': ['flag'], 'if': {'properties': {'flag': {'const': True}}},
                  'then': {}, 'else': {'enum': 42}}
        result = self.compile(schema)
        self.assertEqual(result['code'], 'INVALID_SCHEMA')
        self.assertEqual(result['path'], '#/else')

    def test_invalid_nested_type_reports_schema_location(self):
        result = self.compile({'type': 'object', 'properties': {'a/b': {'type': 42}}})
        self.assertEqual(result['code'], 'INVALID_SCHEMA')
        self.assertEqual(result['path'], '#/properties/a~1b')
