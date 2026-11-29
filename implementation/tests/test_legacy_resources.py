"""Original Draft 6/7 resources retain URI scope and reference-sibling rules."""
import unittest
from jsonschema import Draft6Validator, Draft7Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe

DIALECTS=[('http://json-schema.org/draft-06/schema#',Draft6Validator),
          ('http://json-schema.org/draft-07/schema#',Draft7Validator)]

class LegacyResources(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check(self,fragment,candidates):
        for dialect,validator in DIALECTS:
            schema={'$schema':dialect,**fragment}
            validator.check_schema(schema)
            result=self.compile(schema,128)
            self.assertEqual(result['status'],'compiled',result)
            self.assertEqual(result['artifact']['source_schema'],schema)
            for value in candidates:
                actual=probe(dict(id='legacy-resource',schema=schema,task='',source='',max_output_bytes=128),value)
                self.assertEqual(actual['accepted_value'],validator(schema).is_valid(value),(dialect,value,actual))

    def test_relative_ids_and_scoped_anchor_names(self):
        base={'$id':'https://example.org/root.json',
              'definitions':{
                  'outer':{'$id':'#same','enum':['root']},
                  'child':{'$id':'sub/child.json',
                      'definitions':{'value':{'$id':'#same','enum':['child']}},
                      'type':'object','properties':{'value':{'$ref':'#same'}},
                      'required':['value'],'additionalProperties':False}},
              'type':'object','properties':{'c':{'$ref':'sub/child.json'},'r':{'$ref':'#same'}},
              'required':['c','r'],'additionalProperties':False}
        self.check(base,[{'c':{'value':'child'},'r':'root'},
                         {'c':{'value':'root'},'r':'root'},
                         {'c':{'value':'child'},'r':'child'},{}])
        base['properties']['c']={'$ref':'https://example.org/sub/child.json'}
        self.check(base,[{'c':{'value':'child'},'r':'root'}, {'c':{},'r':'root'}])

    def test_pointer_into_child_retains_child_scope(self):
        self.check({'$id':'https://example.org/root',
                    'definitions':{'value':{'const':'root'},
                        'child':{'$id':'child','definitions':{'value':{'const':'child'}},
                                 'properties':{'x':{'$ref':'#/definitions/value'}}}},
                    'type':'array','items':{'$ref':'#/definitions/child/properties/x'},'maxItems':2},
                   [[],['child'],['child','child'],['root']])

    def test_recursive_child_uses_child_root(self):
        for dialect,validator in DIALECTS:
            schema={'$schema':dialect,'definitions':{
                'node':{'$id':'node.json','anyOf':[{'type':'null'},
                    {'type':'object','properties':{'next':{'$ref':'#'}},
                     'required':['next'],'additionalProperties':False}]}},'$ref':'node.json'}
            result=self.compile(schema,128)
            self.assertEqual(result['status'],'compiled',result)
            for answers,value in [([0],None),([1,0],{'next':None}),([1,1,0],{'next':{'next':None}})]:
                generated=self.call(finite.RUNTIME,result['artifact'],answers)
                self.assertEqual(generated['value'],value,generated)
                self.assertTrue(validator(schema).is_valid(value))

    def test_duplicate_and_missing_resources(self):
        for dialect,_ in DIALECTS:
            duplicate={'$schema':dialect,'definitions':{'a':{'$id':'child'},'b':{'$id':'child'}},'type':'null'}
            self.assertEqual(self.compile(duplicate)['code'],'INVALID_SCHEMA')
            self.assertEqual(self.compile({'$schema':dialect,'$ref':'missing.json'})['code'],'MISSING_DEPENDENCY')
