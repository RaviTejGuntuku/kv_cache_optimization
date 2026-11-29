"""An isolated positive group preserves all nonempty member subsets."""
import itertools
import json
import unittest
from pathlib import Path
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.run_semantic_tasks import compile_schema


class ConditionalPresenceGroup(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def schema(self):
        return {'type': 'object', 'properties': {
            'metal': {'enum': ['gold', 'steel']},
            'mark': {'enum': [9, 14, 18]}, 'image': {'type': 'string', 'maxLength': 4}},
            'required': ['metal'], 'additionalProperties': False,
            'if': {'properties': {'metal': {'const': 'gold'}}},
            'then': {'anyOf': [{'required': ['mark']}, {'required': ['image']}]}}

    def test_all_presence_alternatives(self):
        schema = self.schema()
        self.assertEqual(self.compile(schema)['status'], 'compiled')
        oracle = Draft202012Validator(schema)
        case = dict(id='presence', schema=schema, task='', source='', max_output_bytes=100)
        for metal, mark, image in itertools.product(['gold', 'steel'], [None, 9, 12], [None, '', 'img']):
            value = dict(metal=metal)
            if mark is not None: value['mark'] = mark
            if image is not None: value['image'] = image
            self.assertEqual(probe(case, value)['accepted_value'], oracle.is_valid(value), value)

    def test_impossible_member_does_not_erase_other_choices(self):
        schema = self.schema(); schema['properties']['mark'] = False
        case = dict(id='presence', schema=schema, task='', source='', max_output_bytes=100)
        for metal in ['gold', 'steel']:
            for image in [None, '', 'img']:
                value = dict(metal=metal)
                if image is not None: value['image'] = image
                self.assertEqual(probe(case, value)['accepted_value'], Draft202012Validator(schema).is_valid(value))
        schema['properties']['image'] = False
        self.assertEqual(self.compile(schema)['status'], 'compiled')  # steel survives
        schema['properties']['metal'] = {'const': 'gold'}
        self.assertEqual(self.compile(schema)['code'], 'UNSATISFIABLE_SCHEMA')

    def test_interacting_presence_consequences_remain_rejected(self):
        schema = self.schema()
        schema['then']['anyOf'][0]['properties'] = {'image': {'const': 'x'}}
        self.assertEqual(self.compile(schema)['code'], 'UNSUPPORTED_COMBINATION')

    def test_original_m272_reference_with_both_members(self):
        tasks = json.loads((Path(__file__).resolve().parents[2] /
            'experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']
        task = next(t for t in tasks if t['id'] == 'M-eval-272')
        profile = {'significant_digits': 4, 'min_order': -3, 'max_order': 3}
        source = self.path / 'schema.json'; source.write_text(json.dumps(task['schema']))
        self.assertEqual(compile_schema(source, 8192, profile)['status'], 'compiled')
        case = dict(id=task['id'], schema=task['schema'], task='', source='',
                    max_output_bytes=8192, numeric_profile=profile)
        self.assertTrue(probe(case, task['reference'])['accepted_value'])
        for mark, image in itertools.product([False, True], repeat=2):
            value = dict(task['reference']); value['case_metal'] = 'gold'
            if not mark: value.pop('karat_mark', None)
            if not image: value.pop('hallmark_image_id', None)
            self.assertEqual(probe(case, value)['accepted_value'], mark or image, value)


if __name__ == '__main__':
    unittest.main()
