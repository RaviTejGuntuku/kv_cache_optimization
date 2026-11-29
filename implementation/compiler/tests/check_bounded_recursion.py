"""Schema-mode bounded recursion: exhaustive native-language comparisons."""
import itertools
import json
import subprocess
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite


class BoundedRecursion(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    enumerate = finite.Pipeline.enumerate

    def compile(self, schema, depth):
        source = self.path / 'schema.json'
        source.write_text(json.dumps(schema))
        profile = dict(max_recursive_calls=depth, max_items=2, max_value_bytes=64,
                       max_properties=4, max_key_bytes=32)
        result = subprocess.run([str(finite.COMPILER), str(source), 'schema', 'null',
                                 json.dumps(profile)], capture_output=True, text=True)
        self.assertIn(result.returncode, [0, 1], result.stderr)
        return json.loads(result.stdout)

    def exact(self, schema, depth, expected):
        result = self.compile(schema, depth)
        self.assertEqual(result['status'], 'compiled', result)
        self.assertEqual(result['compilation_limit_failures'], [])
        # Native CLI execution receives a generous explicit document allowance;
        # it does not determine which branches the schema compiler preserves.
        artifact = result['artifact']
        artifact['max_output_bytes'] = 1000000
        actual = self.enumerate(artifact)
        self.assertEqual(actual, {finite.canonical(v) for v in expected})
        validator = Draft202012Validator(schema)
        self.assertTrue(all(validator.is_valid(json.loads(v)) for v in actual))

    def test_optional_chains_and_binary_trees(self):
        for keys, maximum in [(['next'], 3), (['left', 'right'], 3)]:
            schema = {'type': 'object', 'properties': {k: {'$ref': '#'} for k in keys},
                      'additionalProperties': False}
            expected = [{}]
            for depth in range(maximum + 1):
                self.exact(schema, depth, expected)
                missing = object()
                expected = [{k: v for k, v in zip(keys, values) if v is not missing}
                            for values in itertools.product([missing] + expected, repeat=len(keys))]

    def test_recursive_arrays(self):
        schema = {'type': 'array', 'items': {'$ref': '#'}, 'maxItems': 2}
        expected = [[]]
        for depth in range(4):
            self.exact(schema, depth, expected)
            expected = [list(values) for n in range(3)
                        for values in itertools.product(expected, repeat=n)]

    def test_nullable_choices(self):
        for keyword in ['anyOf', 'oneOf']:
            schema = {keyword: [{'type': 'null'}, {'type': 'object',
                       'properties': {'next': {'$ref': '#'}}, 'required': ['next'],
                       'additionalProperties': False}]}
            expected = [None]
            for depth in range(4):
                self.exact(schema, depth, expected)
                expected = [None] + [{'next': v} for v in expected]

    def test_mutual_recursion(self):
        schema = {'type': 'object', 'properties': {'b': {'$ref': '#/$defs/B'}},
                  'additionalProperties': False,
                  '$defs': {'B': {'type': 'object', 'properties': {'a': {'$ref': '#'}},
                                 'additionalProperties': False}}}
        def values(depth, key):
            return [{}] if depth == 0 else [{}] + [
                {key: child} for child in values(depth - 1, 'a' if key == 'b' else 'b')]
        for depth in range(4):
            self.exact(schema, depth, values(depth, 'b'))

    def test_no_exit_is_not_silently_truncated(self):
        schemas = [
            {'type': 'object', 'properties': {'next': {'$ref': '#'}},
             'required': ['next'], 'additionalProperties': False},
            {'type': 'array', 'items': {'$ref': '#'}, 'minItems': 1, 'maxItems': 2},
        ]
        for schema in schemas:
            for depth in range(4):
                result = self.compile(schema, depth)
                self.assertEqual(result['code'], 'EMPTY_WITHIN_GENERATION_DOMAIN', result)

    def test_required_additional_child_retains_empty_profile_reason(self):
        schema = {'type': 'object', 'required': ['child'],
                  'additionalProperties': {'$ref': '#/$defs/N'},
                  '$defs': {'N': {'type': 'object', 'additionalProperties': False,
                                 'properties': {'next': {'$ref': '#/$defs/N'}}}}}
        self.assertEqual(self.compile(schema, 0)['code'], 'EMPTY_WITHIN_GENERATION_DOMAIN')

    def test_operational_failure_still_propagates(self):
        huge = {'type': 'array', 'minItems': 4000000000,
                'items': {'type': 'array', 'minItems': 4000000000, 'items': {'const': 0}}}
        for schema in [{'type': 'object', 'properties': {'optional': huge},
                        'additionalProperties': False}, {'anyOf': [{'type': 'null'}, huge]}]:
            self.assertEqual(self.compile(schema, 2)['code'], 'RESOURCE_PROFILE_UNAVAILABLE')


if __name__ == '__main__':
    unittest.main()
