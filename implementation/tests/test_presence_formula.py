"""Exact one-controller/one-presence-bit Boolean specialization."""
import copy
import itertools
import json
import unittest
from pathlib import Path
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.run_semantic_tasks import compile_schema


class PresenceFormula(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def assert_matches(self, schema, values, profile=None):
        source = self.path / 'schema.json'; source.write_text(json.dumps(schema))
        compiled = compile_schema(source, 8192, profile)
        self.assertEqual(compiled['status'], 'compiled', compiled)
        case = dict(id='presence-formula', schema=schema, task='', source='', max_output_bytes=8192)
        if profile: case['numeric_profile'] = profile
        oracle = Draft202012Validator(schema)
        for value in values:
            self.assertEqual(probe(case, value)['accepted_value'], oracle.is_valid(value), value)
        return compiled

    def test_optional_discriminator_exactly_one(self):
        schema = {'type': 'object', 'properties': {'mode': {'enum': ['a','b']}, 'evidence': {'type':'boolean'}},
                  'additionalProperties': False, 'oneOf': [
                      {'properties': {'mode': {'const':'a'}}, 'required':['evidence']},
                      {'properties': {'mode': {'const':'b'}}}]}
        values = []
        for mode, present in itertools.product([None,'a','b'], [False,True]):
            value = {}
            if mode is not None: value['mode'] = mode
            if present: value['evidence'] = True
            values.append(value)
        self.assert_matches(schema, values)

    def test_multiple_presence_bits_are_not_specialized(self):
        schema = {'type':'object','properties':{'mode':{'enum':['a','b']},'x':{'type':'boolean'},'y':{'type':'boolean'}},
                  'oneOf':[{'properties':{'mode':{'const':'a'}},'required':['x']},
                           {'properties':{'mode':{'const':'a'}},'required':['y']}]}
        result = self.compile(schema)
        self.assertNotEqual(result['status'], 'compiled', result)

    def tasks(self):
        return {t['id']:t for t in json.loads((Path(__file__).resolve().parents[2] /
            'experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']}

    def test_original_m284_truth_table(self):
        task = self.tasks()['M-eval-284']; values = []
        for hull, vessel, report, hazmat in itertools.product(
                ['good','worn','corroded','fractured'], ['cargo','tanker'], [False,True], [False,True]):
            value = copy.deepcopy(task['reference'])
            value.update(hull_keel_condition=hull, vessel_type=vessel)
            if report: value['corrosion_report'] = {'anode_loss_pct':10}
            else: value.pop('corrosion_report',None)
            if hazmat: value['hazmat_certificate_id'] = 'HZ-ABCDE'
            else: value.pop('hazmat_certificate_id',None)
            values.append(value)
        self.assert_matches(task['schema'], values, {'significant_digits':4,'min_order':-3,'max_order':3})

    def test_original_m287_truth_table(self):
        task = self.tasks()['M-eval-287']; values = []
        for biotope, mode, biofilter, volume in itertools.product(
                ['reef','coldwater'], [None,'biological','hybrid','mechanical','chemical'], [False,True], [19,20]):
            value = copy.deepcopy(task['reference']); value['biotope'] = biotope
            if mode is None: value.pop('filtration_mode',None)
            else: value['filtration_mode'] = mode
            if biofilter: value['biofilter'] = {'volume_l':volume}
            else: value.pop('biofilter',None)
            values.append(value)
        missing = copy.deepcopy(task['reference']); missing.pop('cobalt_trace_ppb', None)
        values.append(missing)
        malformed = copy.deepcopy(task['reference']); malformed.update(biotope='coldwater', filtration_mode='mechanical')
        malformed['biofilter'] = {'volume_l': -1}; values.append(malformed)
        extra = copy.deepcopy(task['reference']); extra['source_note'] = 'preserved'; values.append(extra)
        self.assert_matches(task['schema'], values, {'significant_digits':4,'min_order':-3,'max_order':3})


if __name__ == '__main__':
    unittest.main()
