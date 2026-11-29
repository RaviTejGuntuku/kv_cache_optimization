"""Literal/complement partitions retain actual arbitrary string values."""
import itertools
import json
import unittest
from pathlib import Path
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.run_semantic_tasks import compile_schema


class StringControllerPartition(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def schema(self):
        return {'type': 'object', 'properties': {
            'mode': {'type': 'string'}, 'x': {'type': 'boolean'}, 'y': {'type': 'boolean'}},
            'required': ['mode'], 'additionalProperties': False,
            'if': {'properties': {'mode': {'const': 'precision'}}},
            'then': {'required': ['x']}, 'else': {'required': ['y']}}

    def check(self, schema):
        self.assertEqual(self.compile(schema)['status'], 'compiled')
        case = dict(id='string-controller', schema=schema, task='', source='', max_output_bytes=200)
        oracle = Draft202012Validator(schema)
        for mode, x, y in itertools.product([None, '', 'precision', 'competition', 'プリ'], [False, True], [False, True]):
            value = {}
            if mode is not None: value['mode'] = mode
            if x: value['x'] = False
            if y: value['y'] = True
            self.assertEqual(probe(case, value)['accepted_value'], oracle.is_valid(value), value)

    def test_every_branch_and_actual_complement_strings(self):
        self.check(self.schema())

    def test_optional_controller_absence_and_enum(self):
        schema = self.schema(); schema['required'] = []
        self.check(schema)
        schema['if']['required'] = ['mode']
        schema['if']['properties']['mode'] = {'enum': ['precision', 'competition']}
        self.check(schema)

    def test_source_pattern_still_applies(self):
        schema = self.schema(); schema['properties']['mode']['pattern'] = '^p'
        self.check(schema)

    def test_controller_rewrite_and_nested_partition_remain_explicit(self):
        schema = self.schema(); schema['then']['properties'] = {'mode': {'const': 'x'}}
        self.assertEqual(self.compile(schema)['code'], 'UNSUPPORTED_COMBINATION')
        schema = self.schema(); schema['else'] = {'if': {'properties': {'mode': {'const': 'x'}}},
                                                'then': {'required': ['y']}}
        self.assertEqual(self.compile(schema)['code'], 'CONSTRUCTION_UNAVAILABLE')

    def test_original_m253(self):
        tasks = json.loads((Path(__file__).resolve().parents[2] /
            'experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']
        task = next(t for t in tasks if t['id'] == 'M-eval-253')
        profile = {'significant_digits': 4, 'min_order': -3, 'max_order': 3}
        source = self.path / 'schema.json'; source.write_text(json.dumps(task['schema']))
        self.assertEqual(compile_schema(source, 8192, profile)['status'], 'compiled')
        case = dict(id=task['id'], schema=task['schema'], task='', source='',
                    max_output_bytes=8192, numeric_profile=profile)
        self.assertTrue(probe(case, task['reference'])['accepted_value'])
        for mode in ['', 'competition', 'precision', 'プリ']:
            value = dict(task['reference']); value['scoring_mode'] = mode
            value.update(smoke_ring_mm=42.5, bark_crispness_score=8)
            self.assertTrue(probe(case, value)['accepted_value'], mode)
            del value['smoke_ring_mm' if mode == 'precision' else 'bark_crispness_score']
            self.assertFalse(probe(case, value)['accepted_value'], mode)


if __name__ == '__main__':
    unittest.main()
