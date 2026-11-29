import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe

class Exclusions(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def test_finite_exclusion_preserves_exact_remaining_alternatives(self):
        schema={'enum':['a','bb',True,None],'not':{'enum':['bb',None]}}
        artifact=self.compile(schema)['artifact']
        self.assertEqual(artifact['plan']['values'],['a',True])
        for i in [0,1]:self.assertTrue(Draft202012Validator(schema).is_valid(self.call(finite.RUNTIME,artifact,[i])['value']))
        self.assertEqual(self.compile({'const':'a','not':{'const':'a'}})['code'],'UNSATISFIABLE_SCHEMA')

    def test_forbidden_field_cannot_escape_through_extra_object(self):
        schema={'type':'object','properties':{'allowed':{'type':'boolean'}},'not':{'required':['secret']}}
        case=dict(id='forbidden',schema=schema,task='Generate an example',source='',max_output_bytes=100)
        for candidate in [{},{'allowed':True},{'other':1},{'secret':False},{'allowed':True,'secret':None}]:
            self.assertEqual(probe(case,candidate)['accepted_value'],Draft202012Validator(schema).is_valid(candidate))
        schema['required']=['secret']
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')
