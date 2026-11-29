"""Optional record-field matching: absence, quotas, uniqueness and byte limits."""
import itertools
import unittest

from implementation.probe_generation import probe
from implementation.schema_validation import validator_for
from implementation.tests import test_finite as finite
from implementation.tests import test_numeric_profile as numeric


class OptionalRecordContainsTests(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def schema(self, required=True, predicate=None):
        guard = {'type': 'object', 'properties': {'tag': predicate or {'const': 'a'}}}
        if required:
            guard['required'] = ['tag']
        return {'type': 'array', 'maxItems': 2,
                'items': {'type': 'object', 'properties': {
                    'tag': {'type': 'string', 'enum': ['a', 'b']}},
                    'additionalProperties': False},
                'contains': guard, 'minContains': 1, 'maxContains': 1}

    def check_values(self, schema, values, budget=100, profile=None):
        oracle = validator_for(schema)
        case = dict(id='optional-record-contains', schema=schema, task='', source='',
                    max_output_bytes=budget)
        if profile:
            case['numeric_profile'] = profile
        for value in values:
            expected = oracle.is_valid(value) and len(finite.canonical(value).encode()) <= budget
            result = probe(case, value)
            self.assertEqual(result['accepted_value'], expected, (schema, budget, value, result))

    def test_all_small_arrays_absence_semantics_quotas_and_uniqueness(self):
        domain = [{}, {'tag': 'a'}, {'tag': 'b'}]
        values = [list(xs) for n in range(3) for xs in itertools.product(domain, repeat=n)]
        for required, unique, bounds in itertools.product(
                [False, True], [False, True], [(0, 0), (1, 1), (1, 2)]):
            schema = self.schema(required)
            schema.update(uniqueItems=unique, minContains=bounds[0], maxContains=bounds[1])
            self.check_values(schema, values)

    def test_absence_only_partition_and_exact_budget_boundary(self):
        # No present tag can match. Without required, absence still does.
        schema = self.schema(False, {'const': 'z'})
        schema.update(minItems=2, maxItems=2)
        values = [[{}, {'tag': 'a'}], [{'tag': 'b'}, {}], [{}, {}],
                  [{'tag': 'a'}, {'tag': 'b'}]]
        for budget in [15, 16, 30]:
            self.check_values(schema, values, budget)
        # Conversely, all present tags match; omission supplies the nonmatch.
        schema = self.schema(True, {'enum': ['a', 'b']})
        schema.update(minItems=2, maxItems=2)
        for budget in [15, 16, 30]:
            self.check_values(schema, values, budget)

    def test_regular_field_numeric_field_and_other_payloads(self):
        schema = self.schema(False, {'pattern': '^a'})
        schema['items']['properties'] = {
            'tag': {'type': 'string'}, 'payload': {'type': 'boolean'}}
        schema['items']['required'] = ['payload']
        self.check_values(schema, [
            [{'payload': True}, {'tag': 'b', 'payload': False}],
            [{'tag': 'apple', 'payload': True}],
            [{'tag': 'apple', 'payload': True}, {'payload': False}],
            [{'tag': 'b', 'payload': True}],
        ])
        schema = self.schema(True, {'minimum': 1})
        schema['items']['properties']['tag'] = {'type': 'integer', 'minimum': 0, 'maximum': 2}
        self.check_values(schema, [[{}, {'tag': 1}], [{'tag': 2}, {}],
                                   [{'tag': 0}, {}], [{'tag': 1}, {'tag': 2}]],
                          profile=numeric.NumericProfileTests.profile)

    def test_absent_field_cannot_reenter_through_open_additional_properties(self):
        schema = self.schema(False, {'const': 'z'})
        schema['items']['additionalProperties'] = {'type': 'string'}
        self.check_values(schema, [[{'extra': 'yes'}], [{'tag': 'a'}],
                                   [{'extra': 'yes'}, {'tag': 'b'}]])
        schema.update(minItems=1, maxItems=1)
        artifact = self.compile(schema)['artifact']
        decision = self.call(finite.RUNTIME, artifact, [1])
        self.assertEqual(decision['role'], 'additional_field_key')
        self.assertIn('tag', decision['blocked_keys'])
        # A learned filler cannot inject the removed field through open extras.
        result = self.call(finite.RUNTIME, artifact, [1, 'tag'])
        self.assertEqual(result['code'], 'MODEL_OUTPUT_INVALID')

    def test_handoff_exposes_whole_record_predicate_for_optional_field(self):
        for required in [False, True]:
            schema = self.schema(required)
            schema.update(minItems=2, maxItems=2, minContains=0, maxContains=2)
            compiled = self.compile(schema)
            self.assertEqual(compiled['status'], 'compiled', compiled)
            artifact = compiled['artifact']
            self.assertIsNone(artifact['plan']['matching_field'])
            decision = self.call(finite.RUNTIME, artifact, [])
            self.assertEqual(decision['role'], 'contains_count')
            self.assertEqual(decision['matching_schema'], schema['contains'])
            self.assertNotIn('matching_field', decision)

    def test_dependencies_remain_an_explicit_boundary(self):
        schema = self.schema()
        schema['items']['properties']['payload'] = {'type': 'boolean'}
        schema['items']['dependentRequired'] = {'tag': ['payload']}
        result = self.compile(schema)
        self.assertEqual(result['code'], 'CONSTRUCTION_UNAVAILABLE')
        self.assertIn('dependencies', result['message'])
