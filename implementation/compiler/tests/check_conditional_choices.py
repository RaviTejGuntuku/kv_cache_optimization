"""Independent finite-language oracle for local conditional/choice lowering.

Run from repository root with the project Python environment. Kept with compiler
regressions; uses the native runtime solely to enumerate the compiled language.
"""
import json
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
canonical, domain = finite.canonical, finite.domain


class ConditionalChoices(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile
    enumerate = finite.Pipeline.enumerate

    def schema(self, keyword='oneOf'):
        return {
            'type': 'object', 'additionalProperties': False,
            'properties': {'mode': {'enum': ['a', 'b']}, 'tag': {'enum': ['x', 'y']},
                           'flag': {'type': 'boolean'}},
            'required': ['tag'],
            'if': {'properties': {'mode': {'const': 'a'}}},
            'then': {'required': ['flag']},
            keyword: [{'properties': {'tag': {'const': 'x'}}, 'required': ['tag']},
                      {'properties': {'tag': {'const': 'y'}}, 'required': ['tag']}],
        }

    def assert_exact(self, schema):
        result = self.compile(schema)
        self.assertEqual(result['status'], 'compiled', result)
        expected = {canonical(value) for value in domain(schema)}
        actual = self.enumerate(result['artifact'])
        self.assertEqual(actual, expected)
        self.assertTrue(actual)
        validator = Draft202012Validator(schema)
        self.assertTrue(all(validator.is_valid(json.loads(value)) for value in actual))
        return actual

    def test_tagged_oneof_optional_guard_preserves_all_answers(self):
        schema = self.schema()
        actual = self.assert_exact(schema)
        self.assertNotIn(canonical({'mode': 'a', 'tag': 'x'}), actual)
        self.assertNotIn(canonical({'tag': 'x'}), actual)  # absent mode still triggers if
        self.assertIn(canonical({'mode': 'b', 'tag': 'x'}), actual)
        self.assertIn(canonical({'mode': 'a', 'tag': 'y', 'flag': False}), actual)

    def test_overlapping_anyof_is_union_not_exclusive(self):
        schema = self.schema('anyOf')
        schema['properties']['tag']['enum'].append('z')
        schema['anyOf'] = [{'properties': {'tag': {'enum': ['x', 'y']}}},
                           {'properties': {'tag': {'enum': ['y', 'z']}}}]
        actual = self.assert_exact(schema)
        self.assertIn(canonical({'mode': 'b', 'tag': 'y'}), actual)

    def test_presence_oneof_still_excludes_both_and_neither(self):
        schema = self.schema()
        schema['properties'].update(x={'type': 'boolean'}, y={'type': 'boolean'})
        schema['oneOf'] = [{'required': ['x']}, {'required': ['y']}]
        actual = self.assert_exact(schema)
        for wire in actual:
            value = json.loads(wire)
            self.assertEqual(('x' in value) + ('y' in value), 1)

    def test_unsupported_compositions_remain_rejected(self):
        schema = self.schema()
        schema['oneOf'][0]['anyOf'] = [{'required': ['flag']}, {'not': {'required': ['flag']}}]
        self.assertEqual(self.compile(schema)['status'], 'error')
        schema = self.schema()
        schema['then'] = {'if': {'properties': {'tag': {'const': 'x'}}}, 'then': {'required': ['flag']}}
        self.assertEqual(self.compile(schema)['code'], 'UNSUPPORTED_COMBINATION')

    def test_nonexclusive_object_oneof_not_relaxed(self):
        schema = self.schema()
        schema['oneOf'][1]['properties']['tag'] = {'enum': ['x', 'y']}
        self.assertEqual(self.compile(schema)['code'], 'UNSUPPORTED_COMBINATION')


if __name__ == '__main__':
    unittest.main()
