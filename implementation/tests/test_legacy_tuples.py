"""Legacy positional arrays: original-dialect oracle and reference handling."""
import itertools
import unittest
from jsonschema import Draft4Validator, Draft6Validator, Draft7Validator, Draft201909Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe

DIALECTS=[('http://json-schema.org/draft-04/schema#',Draft4Validator),
          ('http://json-schema.org/draft-06/schema#',Draft6Validator),
          ('http://json-schema.org/draft-07/schema#',Draft7Validator),
          ('https://json-schema.org/draft/2019-09/schema',Draft201909Validator)]

class LegacyTuples(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check(self,fragment,candidates):
        for dialect,validator in DIALECTS:
            schema={'$schema':dialect,**fragment}
            validator.check_schema(schema)
            compiled=self.compile(schema,200)
            self.assertEqual(compiled['status'],'compiled',compiled)
            self.assertEqual(compiled['artifact']['source_schema'],schema)
            for candidate in candidates:
                actual=probe(dict(id='legacy-tuple',schema=schema,task='',source='',max_output_bytes=200),candidate)
                self.assertEqual(actual['accepted_value'],validator(schema).is_valid(candidate),
                                 (dialect,candidate,actual))

    def test_closed_prefix_and_optional_positions(self):
        schema={'type':'array','items':[{'enum':['a','b']},{'type':'boolean'}],
                'additionalItems':False,'minItems':1,'maxItems':3}
        candidates=[[],['a'],['b'],['c'],['a',True],['b',False],['a','bad'],['a',True,None]]
        self.check(schema,candidates)

    def test_open_and_typed_tail(self):
        schema={'type':'array','items':[{'enum':['head']}],'maxItems':3}
        self.check(schema,[[],['head'],['head',None],['head',{}],['bad'],['head',1,2,3]])
        self.check(dict(schema,additionalItems={'type':'boolean'}),
                   [[],['head'],['head',True],['head',True,False],['head',1],['bad',True]])

    def test_references_in_prefix_tail_and_into_prefix(self):
        schema={'type':'array','definitions':{'h':{'enum':['head']},'t':{'type':'boolean'}},
                'items':[{'$ref':'#/definitions/h'}],
                'additionalItems':{'$ref':'#/definitions/t'},'maxItems':2}
        self.check(schema,[[],['head'],['head',True],['head','bad'],['bad']])
        self.check({'definitions':{'tuple':{'type':'array','items':[{'enum':['yes']}]}},
                    '$ref':'#/definitions/tuple/items/0'},['yes','no',[]])

    def test_inactive_tail_does_not_close_homogeneous_arrays(self):
        self.check({'type':'array','items':{'enum':['a','b']},'additionalItems':False,'maxItems':2},
                   [[],['a'],['b','a'],['c'],['a','a','a']])

    def test_recursive_prefix_and_tail_use_source_locations(self):
        for dialect,validator in DIALECTS:
            for schema,answers,expected in [
                ({'type':'array','items':[{'$ref':'#'}],'additionalItems':False},[1,0],[[]]),
                ({'type':'array','items':[{'enum':['head']}],
                  'additionalItems':{'$ref':'#'}},[2,0],['head',[]]),
                ({'type':'array','items':[{'type':'object',
                  'properties':{'items':{'type':'array','items':[{'$ref':'#'}],'additionalItems':False}},
                  'required':['items'],'additionalProperties':False}],
                  'additionalItems':False},[1,1,0],[{'items':[[]]}]),
                ({'definitions':{'node':{'type':'array','items':[{'$ref':'#/definitions/node'}],
                                        'additionalItems':False}},
                  '$ref':'#/definitions/node'},[1,1,0],[[[]]])]:
                schema={'$schema':dialect,**schema}
                artifact=self.compile(schema,200)['artifact']
                result=self.call(finite.RUNTIME,artifact,answers)
                self.assertEqual(result['value'],expected,result)
                self.assertTrue(validator(schema).is_valid(result['value']))

    def test_2019_reference_siblings_are_still_enforced(self):
        schema={'$schema':'https://json-schema.org/draft/2019-09/schema',
                '$defs':{'tuple':{'type':'array','items':[{'enum':['a','b']},{'type':'boolean'}],
                                 'additionalItems':False}},
                '$ref':'#/$defs/tuple','minItems':2}
        result=self.compile(schema,200)
        self.assertEqual(result['status'],'compiled',result)
        for value in [[],['a'],['a',True],['b',False],['a',None]]:
            actual=probe(dict(id='2019-tuple-siblings',schema=schema,task='',source='',max_output_bytes=200),value)
            self.assertEqual(actual['accepted_value'],Draft201909Validator(schema).is_valid(value))
