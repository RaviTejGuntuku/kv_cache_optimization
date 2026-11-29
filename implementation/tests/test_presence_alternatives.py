"""Local presence choices retain every feasible field subset, without SAT."""
import itertools
import json
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.run_semantic_tasks import exact_json
from implementation.run_semantic_tasks import ROOT


class PresenceAlternatives(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    compile = finite.Pipeline.compile
    call = finite.Pipeline.call

    def test_all_field_subsets_and_byte_boundaries(self):
        for keyword in ['anyOf', 'oneOf']:
            schema = {'type': 'object', 'properties': {k: {'const': True} for k in ['a', 'b', 'other']},
                      'additionalProperties': False,
                      keyword: [{'required': ['a']}, {'required': ['b']}]}
            validator = Draft202012Validator(schema)
            for bits in itertools.product([False, True], repeat=3):
                value = {k: True for k, present in zip(['a', 'b', 'other'], bits) if present}
                size = len(exact_json(value).encode())
                for budget in [size - 1, size, 100]:
                    case = dict(id='presence', schema=schema, task='', source='', max_output_bytes=budget)
                    with self.subTest(keyword=keyword, value=value, budget=budget):
                        self.assertEqual(probe(case, value)['accepted_value'],
                                         validator.is_valid(value) and size <= budget)

    def test_duplicate_branches_count_separately_for_oneof(self):
        schema = {'type': 'object', 'properties': {'a': {'const': 1}, 'b': {'const': 2}},
                  'additionalProperties': False,
                  'oneOf': [{'required': ['a']}, {'required': ['a']}, {'required': ['b']}]}
        case = dict(id='duplicates', schema=schema, task='', source='', max_output_bytes=100)
        for value in [{}, {'a': 1}, {'b': 2}, {'a': 1, 'b': 2}]:
            self.assertEqual(probe(case, value)['accepted_value'], Draft202012Validator(schema).is_valid(value))
        schema['required'] = ['a']
        self.assertEqual(self.compile(schema)['code'], 'UNSATISFIABLE_SCHEMA')

    def test_undeclared_names_obey_additional_property_scope(self):
        schema = {'type': 'object', 'additionalProperties': {'const': 'v'},
                  'oneOf': [{'required': ['a']}, {'required': ['b']}]}
        case = dict(id='extras', schema=schema, task='', source='', max_output_bytes=100)
        for value in [{'a': 'v'}, {'b': 'v', 'extra': 'v'}, {'a': 'v', 'b': 'v'}, {'a': 3}]:
            self.assertEqual(probe(case, value)['accepted_value'], Draft202012Validator(schema).is_valid(value))
        schema['additionalProperties'] = False
        self.assertEqual(self.compile(schema)['code'], 'UNSATISFIABLE_SCHEMA')

    def test_complex_joint_choices_remain_rejected(self):
        schema = {'type': 'object', 'properties': {'a': {'type': 'boolean'}, 'b': {'type': 'boolean'}},
                  'oneOf': [{'required': ['a']}, {'required': ['b']}], 'dependentRequired': {'a': ['b']}}
        self.assertEqual(self.compile(schema)['code'], 'UNSUPPORTED_COMBINATION')

    def test_original_codeship_schema_with_authored_instance_probes(self):
        manifest = json.loads((ROOT / 'docs/development_suite/manifest.json').read_text())
        original = next(c for c in manifest['cases'] if c['case_id'] == 'D24')
        case = dict(id='D24', schema=original['schema'], task='', source='', max_output_bytes=8192,
                    numeric_profile=dict(significant_digits=16, min_order=-12, max_order=12))
        from implementation.schema_validation import validator_for
        validator = validator_for(case['schema'])
        for value, expected in [({}, True), ({'web': {'image': 'nginx'}}, True),
                                ({'web': {'build': '.'}}, True), ({'web': {}}, False),
                                ({'web': {'build': '.', 'image': 'nginx'}}, False),
                                ({'web': {'image': 'nginx', 'unknown': True}}, False)]:
            with self.subTest(value=value):
                self.assertEqual(validator.is_valid(value), expected)
                self.assertEqual(probe(case, value)['accepted_value'], expected)
