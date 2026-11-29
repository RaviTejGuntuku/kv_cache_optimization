"""Structural feature boundaries; never task-ID, plan-size or time cutoffs."""
import copy
import json
from pathlib import Path
import unittest
from implementation.tests import test_finite as finite
from implementation.sequential_run import prepare_strict_source
from implementation.probe_generation import probe


class IndependentBranchScope(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def group(self):
        return {'type':'object','properties':{'mode':{'enum':['a','b']},
            'x':{'type':'boolean'},'y':{'type':'boolean'}},'required':['mode'],
            'additionalProperties':False,
            'if':{'properties':{'mode':{'const':'a'}}},
            'then':{'anyOf':[{'required':['x']},{'required':['y']}]}}

    def test_positive_group_stays_supported_but_coupling_is_explicit(self):
        schema=self.group();self.assertEqual(self.compile(schema)['status'],'compiled')
        for changed in [dict(minProperties=2),dict(maxProperties=2),
                        dict(dependentRequired={'x':['y']})]:
            rejected=copy.deepcopy(schema);rejected.update(changed)
            result=self.compile(rejected)
            self.assertEqual(result['code'],'UNSUPPORTED_COMBINATION',result)

    def test_redundant_controller_assertions_are_preserved_without_search(self):
        for consequence in [{'required':['mode']},
                            {'properties':{'mode':{'const':'a'}}},
                            {'properties':{'mode':{'enum':['a','b']}}},
                            {'anyOf':[{'required':['mode']},{'required':['x']}]}]:
            schema=self.group();schema['then']=consequence
            self.assertEqual(self.compile(schema)['status'],'compiled')
            case=dict(id='entailed-controller',schema=schema,task='',source='',max_output_bytes=100)
            for mode in ['a','b']:
                self.assertTrue(probe(case,{'mode':mode})['accepted_value'])
        schema=self.group();schema['required']=[];schema['if']['required']=['mode']
        schema['then']={'required':['mode']}
        self.assertEqual(self.compile(schema)['status'],'compiled')

    def test_consequence_cannot_invalidate_chosen_controller(self):
        schema=self.group();schema['then']={'properties':{'mode':{'const':'b'}}}
        self.assertEqual(self.compile(schema)['code'],'UNSUPPORTED_COMBINATION')
        for consequence in [{'required':['mode']},
                            {'anyOf':[{'required':['mode']},{'required':['x']}]}]:
            schema=self.group();schema['required']=[];schema['then']=consequence
            result=self.compile(schema)
            self.assertEqual(result['code'],'UNSUPPORTED_COMBINATION',result)
            self.assertIn('controller',result['message'])

    def test_static_reference_cannot_hide_array_uniqueness(self):
        schema={'type':'array','uniqueItems':True,'items':{'$ref':'#/$defs/record'},
                '$defs':{'record':{'type':'object','properties':{
                    'history':{'type':'array','items':{'type':'boolean'}}},'additionalProperties':False}}}
        result=self.compile(schema)
        self.assertEqual(result['code'],'UNSUPPORTED_COMBINATION',result)
        self.assertIn('containing arrays',result['message'])

    def test_original_eight_production_policy_accepts_six_rejects_two(self):
        tasks={t['id']:t for t in json.loads((Path(__file__).resolve().parents[2]/
            'experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']}
        for identity in ['M-eval-293','M-eval-274','M-eval-283','M-eval-253',
                         'M-eval-272','M-eval-284','M-eval-287','T20']:
            prepared=prepare_strict_source(tasks[identity]['schema'],'',completion_policy={'max_value_bytes':4096})
            if identity in ['M-eval-287','T20']:
                self.assertEqual(prepared['compiled']['code'],'UNSUPPORTED_COMBINATION',(identity,prepared))
            else:
                self.assertEqual(prepared['compiled']['status'],'compiled',(identity,prepared))
                self.assertNotIn('preparation_error',prepared,(identity,prepared))


if __name__=='__main__':unittest.main()
