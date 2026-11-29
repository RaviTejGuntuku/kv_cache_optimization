"""Draft-07 named identifiers, distinct from nested URI resources."""
import unittest
from jsonschema import Draft7Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe

URI='http://json-schema.org/draft-07/schema#'

class Draft7Anchors(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def test_named_anchor_and_pointer_alias_agree(self):
        schema={'$schema':URI,'$id':'https://example.org/root.json',
                'definitions':{'value':{'$id':'#Color:1.a-b_c','enum':['red','blue']},
                               'alias':{'$ref':'#Color:1.a-b_c'}},
                'type':'object','properties':{'a':{'$ref':'#/definitions/alias'},'b':{'$ref':'#Color:1.a-b_c'}},
                'required':['a','b'],'additionalProperties':False}
        artifact=self.compile(schema)['artifact']
        self.assertEqual(artifact['source_schema'],schema)
        oracle=Draft7Validator(schema)
        for a in ['red','blue','wrong']:
            for b in ['red','blue','wrong']:
                value=dict(a=a,b=b)
                self.assertEqual(probe(dict(id='draft7-anchors',schema=schema,task='',source='',max_output_bytes=100),value)['accepted_value'],oracle.is_valid(value))
        schema={'$schema':URI,'definitions':{'x':{'$id':'#name','const':'yes'}},'$ref':'#%6Eame'}
        self.assertEqual(self.call(finite.RUNTIME,self.compile(schema)['artifact'],[])['value'],'yes')

    def test_undefined_identifiers_and_resource_changes_are_explicit(self):
        for identifier in ['#/properties/x','#1bad','#bad/name','#_bad','https://example.org/x#name']:
            schema={'$schema':URI,'type':'object','properties':{'x':{'$id':identifier,'type':'string'}}}
            self.assertEqual(self.compile(schema)['code'],'UNSUPPORTED_DIALECT',identifier)
        schema={'$schema':URI,'definitions':{'x':{'$id':'other.json','const':'wrong'}},'$ref':'#/definitions/x'}
        self.assertEqual(self.call(finite.RUNTIME,self.compile(schema)['artifact'],[])['value'],'wrong')

    def test_empty_fragment_root_identifier(self):
        schema={'$schema':URI,'$id':'#','const':'ok'}
        self.assertEqual(self.call(finite.RUNTIME,self.compile(schema)['artifact'],[])['value'],'ok')

    def test_boundaries_duplicates_and_annotation_payloads(self):
        schema={'$schema':URI,'definitions':{
            'inner':{'$id':'other.json','definitions':{'x':{'$id':'#same','const':'wrong'}}},
            'outer':{'$id':'#same','const':'right'}},'$ref':'#same'}
        self.assertEqual(self.call(finite.RUNTIME,self.compile(schema)['artifact'],[])['value'],'right')
        schema={'$schema':URI,'definitions':{'a':{'$id':'#same'},'b':{'$id':'#same'}},'type':'string'}
        self.assertEqual(self.compile(schema)['code'],'INVALID_SCHEMA')
        for container in ['default','examples','x-extension','$defs']:
            payload={'$id':'#fake','const':'wrong'}
            schema={'$schema':URI,container:[payload] if container=='examples' else {'x':payload},'$ref':'#fake'}
            self.assertEqual(self.compile(schema)['code'],'MISSING_DEPENDENCY',container)

    def test_id_sibling_of_reference_is_ignored(self):
        invalid={'$schema':URI,'definitions':{'x':{'const':1}},'$id':4,'$ref':'#/definitions/x'}
        self.assertEqual(self.compile(invalid)['code'],'INVALID_SCHEMA')
        schema={'$schema':URI,'definitions':{'target':{'const':'right'},
            'alias':{'$id':'other.json','$ref':'#/definitions/target'}},'$ref':'#/definitions/alias'}
        self.assertEqual(self.call(finite.RUNTIME,self.compile(schema)['artifact'],[])['value'],'right')
        schema={'$schema':URI,'definitions':{'target':{'const':'right'},
            'alias':{'$id':'#alias','$ref':'#/definitions/target'}},'$ref':'#alias'}
        self.assertEqual(self.compile(schema)['code'],'MISSING_DEPENDENCY')
