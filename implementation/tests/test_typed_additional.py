"""Typed extra properties preserve declared-key and byte-budget semantics."""
import itertools
import json
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe

class TypedAdditionalProperties(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def test_required_undeclared_key_uses_extra_value_schema(self):
        schema={'type':'object','required':['id'],'additionalProperties':{'type':'string'}}
        case=dict(id='required-extra',schema=schema,task='',source='',max_output_bytes=100)
        for value in [{'id':'three'},{'id':3},{'id':'three','other':'text'},{'id':'three','other':False},{}]:
            self.assertEqual(probe(case,value)['accepted_value'],Draft202012Validator(schema).is_valid(value),value)

    def test_declared_keys_do_not_escape_their_own_constraints(self):
        schema={'type':'object','properties':{'fixed':False,'n':{'type':'boolean'}},'additionalProperties':{'const':'v'}}
        case=dict(id='declared',schema=schema,task='',source='',max_output_bytes=100)
        for value in [{'fixed':'v'},{'n':'v'},{'n':True,'extra':'v'},{'extra':False}]:
            self.assertEqual(probe(case,value)['accepted_value'],Draft202012Validator(schema).is_valid(value),value)

    def test_impossible_extras_close_only_the_extra_domain(self):
        schema={'type':'object','additionalProperties':False}
        self.assertEqual(self.call(finite.RUNTIME,self.compile(schema)['artifact'],[])['value'],{})
        schema['additionalProperties']={'type':'string','minLength':10,'maxLength':1}
        self.assertEqual(self.call(finite.RUNTIME,self.compile(schema)['artifact'],[])['value'],{})
        schema['required']=['x']
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')

    def test_nested_typed_values_and_exact_key_reservation(self):
        schema={'type':'object','additionalProperties':{'type':'array','items':{'const':'v'},'minItems':1,'maxItems':1}}
        case=dict(id='nested',schema=schema,task='',source='',max_output_bytes=100)
        self.assertTrue(probe(case,{'x':['v'],'other':['v']})['accepted_value'])
        self.assertFalse(probe(case,{'x':[]})['accepted_value'])
        # The extra value costs five bytes; its key may not consume that reserve.
        artifact=self.compile(schema,10)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,'""'])['value'],{'':['v']})
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,'"x"'])['code'],'MODEL_OUTPUT_INVALID')

    def test_small_dictionary_reachability_across_budgets(self):
        schema={'type':'object','additionalProperties':{'type':'boolean'}}
        for budget in [2,8,9,10,16,20]:
            case=dict(id='small',schema=schema,task='',source='',max_output_bytes=budget)
            for size in range(3):
                for keys in itertools.combinations(['','a'],size):
                    for values in itertools.product([False,True],repeat=size):
                        value=dict(zip(keys,values));wire=json.dumps(value,separators=(',',':'))
                        self.assertEqual(probe(case,value)['accepted_value'],len(wire)<=budget,(budget,value))
