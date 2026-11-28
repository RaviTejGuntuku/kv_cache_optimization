"""Conditional specialization precedes local object-cardinality construction."""
import unittest
from implementation.tests import test_finite as finite


class ConditionalPropertyCounts(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile
    enumerate = finite.Pipeline.enumerate

    def test_conditional_counts_preserve_all_feasible_objects(self):
        for bound in [1, 2, 3]:
            schema = {'type': 'object', 'properties': {
                'mode': {'type': 'boolean'}, 'x': {'type': 'boolean'}, 'y': {'type': 'boolean'}},
                'required': ['mode'], 'additionalProperties': False, 'maxProperties': bound,
                'if': {'properties': {'mode': {'const': True}}, 'required': ['mode']},
                'then': {'required': ['x']}, 'else': {'required': ['y']}}
            expected = {finite.canonical(v) for v in finite.domain(schema)}
            result = self.compile(schema)
            if not expected:
                self.assertEqual(result['code'], 'UNSATISFIABLE_SCHEMA', result)
            else:
                self.assertEqual(result['status'], 'compiled', result)
                self.assertEqual(self.enumerate(result['artifact']), expected)

    def test_counts_in_consequences_and_dead_controller_alternative(self):
        schema = {'type': 'object', 'properties': {'mode': {'type': 'boolean'}, 'x': {'const': 1}},
                  'required': ['mode'], 'additionalProperties': False,
                  'if': {'properties': {'mode': {'const': True}}, 'required': ['mode']},
                  'then': {'minProperties': 3}, 'else': {'maxProperties': 1}}
        result = self.compile(schema)
        self.assertEqual(result['status'], 'compiled', result)
        self.assertEqual(self.enumerate(result['artifact']), {finite.canonical({'mode': False})})

    def test_dependency_count_combination_is_not_relaxed(self):
        schema = {'type': 'object', 'properties': {'mode': {'type': 'boolean'}, 'x': {'type': 'boolean'}},
                  'required': ['mode'], 'additionalProperties': False, 'maxProperties': 2,
                  'dependentRequired': {'mode': ['x']},
                  'if': {'properties': {'mode': {'const': True}}}, 'then': {'required': ['x']}}
        self.assertEqual(self.compile(schema)['status'], 'error')
