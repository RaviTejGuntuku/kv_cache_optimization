"""Reference siblings use the same intersection policy as explicit constraints."""
import unittest

from jsonschema import Draft202012Validator, Draft7Validator
from implementation.probe_generation import probe
from implementation.tests import test_finite as finite


class ReferenceSiblingTests(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def assert_language(self, schema, values, validator=Draft202012Validator):
        self.assertEqual(self.compile(schema)['status'], 'compiled')
        case = dict(id='reference-siblings', schema=schema, task='', source='',
                    max_output_bytes=100)
        for value in values:
            with self.subTest(value=value):
                self.assertEqual(probe(case, value)['accepted_value'],
                                 validator(schema).is_valid(value))

    def test_string_intersection_and_encoded_reference(self):
        schema = {'$defs': {'%name': {'type': 'string', 'maxLength': 4}},
                  '$ref': '#/$defs/%25name', 'minLength': 2}
        self.assert_language(schema, ['', 'a', 'ab', 'abcd', 'abcde', 2, None])

    def test_finite_target_preserves_every_surviving_alternative(self):
        schema = {'$defs': {'x': {'enum': ['a', 'bb', 'cc', 'ddd']}},
                  '$ref': '#/$defs/x', 'type': 'string', 'minLength': 2,
                  'maxLength': 2}
        self.assert_language(schema, ['a', 'bb', 'cc', 'ddd', 'zz', None])
        schema['minLength'] = 5
        self.assertEqual(self.compile(schema)['code'], 'UNSATISFIABLE_SCHEMA')

    def test_shared_constraints_with_one_choice_but_not_two(self):
        schema = {'$defs': {'x': {'anyOf': [{'const': 'a'}, {'const': 'bb'}]}},
                  '$ref': '#/$defs/x', 'type': 'string', 'minLength': 2}
        self.assert_language(schema, ['a', 'bb', 'cc', None])
        schema['anyOf'] = [{'const': 'bb'}, {'const': 'cc'}]
        self.assertEqual(self.compile(schema)['code'], 'UNSUPPORTED_COMBINATION')

    def test_legacy_reference_siblings_are_ignored(self):
        schema = {'$schema': 'http://json-schema.org/draft-07/schema#',
                  'definitions': {'x': {'enum': ['a', 'bb']}},
                  '$ref': '#/definitions/x', 'minLength': 2, 'const': 'wrong'}
        self.assert_language(schema, ['a', 'bb', 'wrong', None], Draft7Validator)

    def test_unsupported_assertions_and_reference_cycles_stay_explicit(self):
        schema = {'$defs': {'x': {'type': 'string'}},
                  '$ref': '#/$defs/x', '$dynamicRef': '#elsewhere'}
        self.assertEqual(self.compile(schema)['code'], 'UNSUPPORTED_FEATURE')
        self.assertEqual(self.compile({'$ref': '#', 'type': 'string'})['code'],
                         'CONSTRUCTION_UNAVAILABLE')

    def test_object_scopes_are_intersected_not_merged(self):
        schema = {'$defs': {'x': {'type': 'object',
                                 'properties': {'a': {'const': 'yes'}},
                                 'additionalProperties': False}},
                  '$ref': '#/$defs/x', 'required': ['a']}
        self.assert_language(schema, [{}, {'a': 'yes'}, {'a': 'no'},
                                      {'a': 'yes', 'b': 1}])
        schema['properties'] = {'b': {'const': 1}}
        schema['required'] = ['a', 'b']
        self.assertEqual(self.compile(schema)['code'], 'UNSATISFIABLE_SCHEMA')
