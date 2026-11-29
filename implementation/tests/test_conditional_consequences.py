"""Isolated consequences intersect constraints without rewriting controllers."""
import itertools
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe


class ConditionalConsequences(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check(self,schema,values):
        result=self.compile(schema)
        self.assertEqual(result['status'],'compiled',result)
        oracle=Draft202012Validator(schema)
        for value in values:
            result=probe(dict(id='conditional-consequences',schema=schema,task='',source='',max_output_bytes=200),value)
            self.assertEqual(result['accepted_value'],oracle.is_valid(value),(value,result))

    def schema(self):
        return {'type':'object','properties':{
            'method':{'enum':['ground','air']},'label':{'type':'string','maxLength':4},
            'items':{'type':'array','items':{'enum':['a','b']},'maxItems':2}},
            'required':['method','label','items'],'additionalProperties':False,
            'if':{'properties':{'method':{'const':'air'}},'required':['method']},
            'then':{'properties':{'label':{'minLength':2},'items':{'minItems':1}}},
            'else':{'properties':{'label':{'maxLength':1},'items':{'maxItems':0}}}}

    def test_every_small_value_alternative(self):
        values=[dict(method=m,label=s,items=items) for m,s,items in
                itertools.product(['ground','air','other'],['','a','ab','abcde'],[[],['a'],['b'],['a','b']])]
        self.check(self.schema(),values)

    def test_absent_controller_uses_actual_guard_truth(self):
        for require_guard in [False,True]:
            schema=self.schema();schema['required'].remove('method')
            if not require_guard:del schema['if']['required']
            self.check(schema,[{'label':s,'items':items} for s,items in
                               itertools.product(['','ab'],[[],['a']])])

    def test_closed_scopes_and_infeasible_alternatives(self):
        schema={'type':'object','properties':{'mode':{'enum':['a','b']}},
                'required':['mode'],'additionalProperties':False,
                'if':{'properties':{'mode':{'const':'a'}}},
                'then':{'properties':{'extra':{'type':'string'}},'required':['extra']}}
        self.check(schema,[{'mode':'a'},{'mode':'a','extra':'x'},{'mode':'b'}])
        schema['then']={'additionalProperties':False}
        self.check(schema,[{'mode':'a'},{'mode':'b'},{}])

    def test_controller_rewrites_and_composition_remain_rejected(self):
        for consequence in [{'properties':{'method':{'const':'ground'}}},
                            {'anyOf':[{'required':['label']},{}]},
                            {'if':{'required':['label']},'then':False}]:
            schema=self.schema();schema['then']=consequence
            self.assertEqual(self.compile(schema)['code'],'UNSUPPORTED_COMBINATION')
