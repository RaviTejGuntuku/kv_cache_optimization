"""Derived bounds preserve finite alternatives and reject unproved completion."""
import itertools
import json
import unittest

from implementation.completion_certificate import (
    BACKEND_MAX_BYTES, CompletionUncertified, NoInstanceWithinLimits,
    bound_schema, certify_artifact,
)
from implementation.tests import test_finite as finite


class CompletionCertificate(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile
    enumerate = finite.Pipeline.enumerate
    def prepared(self, schema, policy=None):
        result = self.compile(bound_schema(schema, policy), BACKEND_MAX_BYTES)
        self.assertEqual(result['status'], 'compiled', result)
        self.assertFalse(result.get('compilation_limit_failures'), result)
        return certify_artifact(result['artifact'], policy)

    def test_preserves_all_finite_object_choices(self):
        schema = {'type': 'object', 'properties': {
            'x': {'enum': [False, 'a long alternative']},
            'y': {'enum': [0, 1]}}, 'required': ['x'], 'additionalProperties': False}
        original = self.compile(schema, BACKEND_MAX_BYTES)['artifact']
        prepared = certify_artifact(original)
        self.assertEqual(self.enumerate(original), self.enumerate(prepared['artifact']))
        self.assertEqual(len(self.enumerate(prepared['artifact'])), 6)
        self.assertGreater(prepared['certificate']['max_document_bytes'], 20)
        self.assertEqual(prepared['certificate']['max_holes'], 3)
        self.assertEqual(original['max_output_bytes'], BACKEND_MAX_BYTES)

    def test_unbounded_array_uses_local_default(self):
        prepared = self.prepared({'type': 'array', 'items': {'enum': [0, 1]}}, {'max_items': 3})
        self.assertEqual(len(self.enumerate(prepared['artifact'])), 15)
        self.assertEqual(prepared['certificate']['max_document_bytes'], 7)
        self.assertIn([0, 3], prepared['domains']['count_ranges'])

    def test_explicit_limits_preserved(self):
        schema = {'type': 'array', 'maxItems': 4, 'items': {'const': 0}}
        prepared = self.prepared(schema, {'max_items': 2})
        self.assertEqual(len(self.enumerate(prepared['artifact'])), 5)
        self.assertEqual(bound_schema({'type': 'string', 'maxLength': 50}, {'max_value_bytes': 8})['maxLength'], 50)

    def test_tuple_and_unique_array(self):
        for schema in [
            {'type': 'array', 'prefixItems': [{'enum': [0, 1]}, {'const': False}], 'items': False},
            {'type': 'array', 'items': {'enum': [0, 1, 2]}, 'uniqueItems': True, 'maxItems': 2},
        ]:
            original = self.compile(schema, BACKEND_MAX_BYTES)['artifact']
            prepared = certify_artifact(original)
            if schema.get('uniqueItems'):
                for n in range(3):
                    for values in itertools.permutations(range(3), n):
                        answer = [n] + [str(v) for v in values]
                        result = self.call(finite.RUNTIME, prepared['artifact'], answer)
                        self.assertEqual(result['status'], 'success', result)
                        self.assertEqual(result['value'], list(values))
            else:
                self.assertEqual(self.enumerate(original), self.enumerate(prepared['artifact']))

    def test_counted_dictionary_rebuilds_bounded_key_capacity(self):
        schema = {'type': 'object', 'propertyNames': {'enum': ['a', 'bbbb', 'cccccc']},
                  'additionalProperties': {'const': 0}, 'minProperties': 2, 'maxProperties': 2}
        prepared = self.prepared(schema, {'max_key_bytes': 6})
        for answers in [['"a"', '"bbbb"'], ['"bbbb"', '"a"']]:
            result = self.call(finite.RUNTIME, prepared['artifact'], answers)
            self.assertEqual(result['status'], 'success', result)
            self.assertEqual(result['value'], {'a': 0, 'bbbb': 0})
        plan = prepared['artifact']['plan']
        self.assertEqual(len(plan['property_counts']['capacities'][0]), 9)
        self.assertEqual(plan['completion_max_key_bytes'], 8)
        result = self.call(finite.RUNTIME, prepared['artifact'], ['"a"', '"cccccc"'])
        self.assertEqual(result['status'], 'success', result)
        self.assertEqual(result['value'], {'a': 0, 'cccccc': 0})

    def test_source_transform_does_not_rewrite_instances(self):
        literal = {'type': 'string', 'properties': {'x': {'type': 'array'}}}
        schema = {'const': literal, '$defs': {'a': {'type': 'array', 'items': {'type': 'string'}}}}
        bounded = bound_schema(schema)
        self.assertEqual(bounded['const'], literal)
        self.assertNotIn('maxItems', bounded['$defs']['a'])
        self.assertNotIn('maxLength', bounded['$defs']['a']['items'])
        self.assertNotIn('maxItems', schema['$defs']['a'])

    def test_predicate_defaults_never_change_conditional_truth(self):
        from jsonschema import Draft202012Validator
        schema = {'type': 'object', 'properties': {'x': {'const': 'a' * 300}, 'y': {'const': 1}},
                  'required': ['x'], 'additionalProperties': False,
                  'if': {'properties': {'x': {'type': 'string'}}, 'required': ['x']},
                  'then': {'required': ['y']}}
        prepared = self.prepared(schema)
        outputs = self.enumerate(prepared['artifact'])
        self.assertEqual(len(outputs), 1)
        for wire in outputs:
            self.assertTrue(Draft202012Validator(schema).is_valid(json.loads(wire)))
        self.assertEqual(bound_schema(schema), schema)

    def test_bounded_any_json_preserves_all_types(self):
        result = self.prepared({}, {'max_json_depth': 0})
        artifact = result['artifact']
        for answers, expected in [([0, '1'], 1), ([1, 'abc'], 'abc'),
                                  ([2, 0], False), ([3], None), ([4], []), ([5], {})]:
            row = self.call(finite.RUNTIME, artifact, answers)
            self.assertEqual(row['status'], 'success', row)
            self.assertEqual(row['value'], expected)
        self.assertEqual(len(artifact['procedures']), 1)

    def test_bounded_any_json_nested_array(self):
        artifact = self.prepared({}, {'max_json_depth': 1, 'max_items': 2})['artifact']
        row = self.call(finite.RUNTIME, artifact, [4, 1, 1, 'abc'])
        self.assertEqual(row['status'], 'success', row)
        self.assertEqual(row['value'], ['abc'])
        self.assertEqual(len(artifact['procedures']), 2)
        self.assertNotIn('"op": "json"', json.dumps(artifact['procedures']))

    def test_large_maximum_is_not_an_allocation_or_support_cutoff(self):
        schema = {'type': 'array', 'items': {'type': 'string', 'maxLength': 1000000},
                  'maxItems': 100}
        artifact = self.prepared(schema)['artifact']
        self.assertGreater(artifact['max_output_bytes'], BACKEND_MAX_BYTES)
        row = self.call(finite.RUNTIME, artifact, [0])
        self.assertEqual(row['status'], 'success', row)
        self.assertEqual(row['value'], [])

    def test_schema_mode_retains_large_optional_alternative(self):
        schema = {'type': 'object', 'properties': {
            'x': {'type': 'string', 'minLength': 100000001}},
            'additionalProperties': False}
        compiled = self.compile(schema, 'schema')
        self.assertEqual(compiled['status'], 'compiled', compiled)
        self.assertIsNone(compiled['artifact']['max_output_bytes'])
        artifact = certify_artifact(compiled['artifact'])['artifact']
        pending = self.call(finite.RUNTIME, artifact, [])
        self.assertEqual(pending['status'], 'need_input', pending)
        self.assertEqual(len(pending['options']), 2)
        row = self.call(finite.RUNTIME, artifact, [0])
        self.assertEqual(row['status'], 'success', row)
        self.assertEqual(row['value'], {})

    def test_required_lengths_raise_fallbacks_instead_of_rejecting(self):
        schema = {'type': 'string', 'minLength': 300}
        artifact = self.prepared(schema)['artifact']
        self.assertGreaterEqual(artifact['plan']['completion_max_bytes'], 1802)
        row = self.call(finite.RUNTIME, artifact, ['x' * 300])
        self.assertEqual(row['status'], 'success', row)
        array = self.prepared({'type': 'array', 'items': {'const': 0}, 'minItems': 17})['artifact']
        self.assertEqual(array['plan']['max_items'], 17)
        row = self.call(finite.RUNTIME, array, [])
        self.assertEqual(row['status'], 'success', row)
        self.assertEqual(row['value'], [0] * 17)

    def test_rejects_smaller_compilation_and_unknown_operator(self):
        original = self.compile({'const': 1})['artifact']
        with self.assertRaisesRegex(CompletionUncertified, 'smaller compilation'):
            certify_artifact(original)
        original['max_output_bytes'] = BACKEND_MAX_BYTES
        original['plan'] = {'op': 'future_unproved_operator', 'min_bytes': 1}
        with self.assertRaisesRegex(CompletionUncertified, 'Unsupported plan operator'):
            certify_artifact(original)

    def test_unbounded_array_minimum_exceeding_default_is_preserved(self):
        original = self.compile({'type': 'array', 'minItems': 3, 'items': {'const': 0}}, BACKEND_MAX_BYTES)['artifact']
        result = certify_artifact(original, {'max_items': 2})
        self.assertEqual(result['artifact']['plan']['min_items'], 3)
        self.assertEqual(result['artifact']['plan']['max_items'], 3)

    def test_string_and_dfa_inventory(self):
        for schema in [{'type': 'string'}, {'type': 'string', 'pattern': '^[ab]+$', 'maxLength': 5}]:
            prepared = self.prepared(schema)
            self.assertEqual(len(prepared['domains']['native_specs']), 1)
            self.assertIn(prepared['domains']['native_specs'][0]['kind'], ('string', 'dfa'))
            self.assertGreater(prepared['certificate']['max_document_bytes'], 0)


if __name__ == '__main__':
    unittest.main()
