"""One finite controller selects complete, independent residual schemas AOT."""
import copy
import itertools
import unittest

from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe


class FiniteConditionalGroups(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile
    enumerate = finite.Pipeline.enumerate
    assert_language = finite.Pipeline.assert_language

    def schema(self):
        return {'type': 'object', 'properties': {
            'kind': {'enum': ['a', 'b']}, 'data': {'enum': [0, 1, 2]}},
            'required': ['kind', 'data'], 'additionalProperties': False,
            'allOf': [
                {'if': {'properties': {'kind': {'const': kind}}},
                 'then': {'properties': {'data': {'const': value}}}}
                for kind, value in [('a', 0), ('b', 1)]]}

    def check(self, schema, candidates, budget=128):
        result = self.compile(schema, budget)
        self.assertEqual(result['status'], 'compiled', result)
        validator = Draft202012Validator(schema)
        case = dict(id='finite-conditional-group', schema=schema, task='',
                    source='', max_output_bytes=budget)
        for value in candidates:
            self.assertEqual(probe(case, value)['accepted_value'],
                             validator.is_valid(value), (value, result))

    def test_every_finite_alternative_and_budget(self):
        self.assert_language(self.schema(), [2, 20, 21, 22, 30, 64])
        self.check(self.schema(), [dict(kind=k, data=v) for k, v in
                                  itertools.product(['a', 'b', 'other'], [0, 1, 2])])

    def test_optional_absence_is_not_null_or_arbitrary_branch(self):
        schema = self.schema()
        schema['required'] = ['data']
        # Requiring the controller in each guard leaves absence unconstrained.
        for branch in schema['allOf']:
            branch['if']['required'] = ['kind']
        self.assert_language(schema, [10, 20, 30, 64])
        # Vacuous guards both fire on absence. Disjoint targets allow exact
        # merging without allowing shared active consequence writes.
        schema = {'type': 'object', 'properties': {
            'kind': {'enum': ['a', 'b']}, 'x': {'enum': [0, 1]}, 'y': {'enum': [0, 1]}},
            'required': ['x', 'y'], 'additionalProperties': False,
            'allOf': [
                {'if': {'properties': {'kind': {'const': 'a'}}},
                 'then': {'properties': {'x': {'const': 0}}}},
                {'if': {'properties': {'kind': {'const': 'b'}}},
                 'then': {'properties': {'y': {'const': 1}}}}]}
        self.assert_language(schema, [13, 20, 30, 64])

    def test_base_conjunct_scopes_and_impossible_branch(self):
        schema = self.schema()
        base = {key: schema.pop(key) for key in ['properties', 'required', 'additionalProperties']}
        schema['allOf'].insert(0, base)
        schema['allOf'][1]['then']['properties']['data'] = False
        self.check(schema, [{'kind': 'a', 'data': 0}, {'kind': 'b', 'data': 1},
                            {'kind': 'b', 'data': 1, 'extra': 0}])
        # A branch's own additionalProperties scope must never be flattened.
        closed = self.schema()
        closed['allOf'][0]['then'] = {'properties': {'new': {'const': 0}}, 'required': ['new']}
        self.check(closed, [{'kind': 'a', 'data': 0, 'new': 0}, {'kind': 'b', 'data': 1}])

    def test_boolean_controller_and_else(self):
        schema = self.schema()
        schema['properties']['kind'] = {'type': 'boolean'}
        for branch, value in zip(schema['allOf'], [False, True]):
            branch['if']['properties']['kind'] = {'const': value}
        self.assert_language(schema, [20, 30, 64])
        schema['allOf'][0]['else'] = False
        self.assert_language(schema, [20, 30, 64])

    def test_forbidden_field_else_preserves_all_residuals(self):
        schema = {'type': 'object', 'properties': {
            'status': {'enum': ['pending', 'active', 'retired']},
            'publications': {'enum': [0, 1]}, 'retirement_reasons': {'enum': [0, 1]}},
            'required': ['status'], 'additionalProperties': False,
            'allOf': [
                {'if': {'properties': {'status': {'const': 'active'}}, 'required': ['status']},
                 'then': {'required': ['publications']}},
                {'if': {'properties': {'status': {'const': 'retired'}}, 'required': ['status']},
                 'then': {'required': ['retirement_reasons']},
                 'else': {'not': {'required': ['retirement_reasons']},
                          'properties': {'retirement_reasons': {'const': 1}}}}]}
        self.assert_language(schema, [20, 40, 64, 100])
        # Optional absence takes both else outcomes because guards require status.
        schema['required'] = []
        self.assert_language(schema, [2, 20, 40, 64, 100])
        # A forbidden AND required field makes only that outcome impossible.
        schema['allOf'][1]['else']['required'] = ['retirement_reasons']
        self.assert_language(schema, [2, 40, 64, 100])

    def test_forbidden_controller_and_general_negation_still_reject(self):
        for negation in [{'required': ['kind']},
                         {'required': ['data', 'other']},
                         {'properties': {'data': {'const': 0}}}]:
            schema = self.schema()
            schema['allOf'][0]['else'] = {'not': negation}
            self.assertEqual(self.compile(schema)['status'], 'error', schema)

    def test_reject_policy_expansions(self):
        variants = []
        schema = self.schema()
        schema['properties']['kind'] = {'type': 'string'}
        variants.append(schema)  # Unknown values cannot be discarded.
        schema = self.schema()
        schema['allOf'][0]['then']['properties']['kind'] = {'const': 'a'}
        variants.append(schema)
        schema = self.schema()
        schema['allOf'][1]['if']['properties'] = {'data': {'const': 1}}
        variants.append(schema)
        schema = self.schema()
        schema['allOf'][1]['then'] = {'if': {'required': ['data']}, 'then': False}
        variants.append(schema)
        schema = self.schema()
        schema['allOf'][1]['if'] = copy.deepcopy(schema['allOf'][0]['if'])
        variants.append(schema)  # Simultaneously active overlapping targets.
        for schema in variants:
            self.assertEqual(self.compile(schema)['status'], 'error', schema)
