"""Bundled resources: original scopes, URI resolution, anchors and recursion."""
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe

class StaticResources(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check(self,schema,values):
        compiled=self.compile(schema,128)
        self.assertEqual(compiled['status'],'compiled',compiled)
        self.assertEqual(compiled['artifact']['source_schema'],schema)
        for value in values:
            actual=probe(dict(id='resources',schema=schema,task='',source='',max_output_bytes=128),value)
            self.assertEqual(actual['accepted_value'],Draft202012Validator(schema).is_valid(value),(value,actual))

    def test_relative_resources_and_anchor_namespaces(self):
        schema={'$id':'https://example.org/schemas/root.json',
                '$defs':{'child':{'$id':'sub/child.json','$ref':'../peer.json#local'},
                         'peer':{'$id':'peer.json','$anchor':'local','const':'peer'},
                         'outer':{'$anchor':'local','const':'root'}},
                '$ref':'sub/child.json'}
        self.check(schema,['peer','root','wrong'])
        schema['$ref']='#local'
        self.check(schema,['peer','root'])
        schema['$ref']='https://example.org/schemas/peer.json#local'
        self.check(schema,['peer','root'])

    def test_root_uri_alias_and_pointer_into_child(self):
        schema={'$id':'https://example.org/root',
                '$defs':{'value':{'const':'root'},'child':{'$id':'child',
                    '$defs':{'value':{'const':'child'}},
                    'properties':{'x':{'$ref':'#/$defs/value'}}}},
                '$ref':'#/$defs/child/properties/x'}
        self.check(schema,['child','root'])
        schema['$ref']='https://example.org/root#/$defs/value'
        self.check(schema,['root','child'])

    def test_reference_sibling_expansion_keeps_source_context(self):
        schema={'$id':'https://example.org/root',
                '$defs':{'base':{'$ref':'#/$defs/value'},'value':{'const':'right'}},
                '$ref':'#/$defs/base',
                'allOf':[{'$id':'other','$defs':{'value':{'const':'wrong'}},'type':'string'}]}
        self.check(schema,['right','wrong'])

    def test_recursive_embedded_resource_uses_its_own_root(self):
        schema={'$id':'https://example.org/root',
                '$defs':{'node':{'$id':'node.json','anyOf':[{'type':'null'},
                    {'type':'object','properties':{'next':{'$ref':'#'}},
                     'required':['next'],'additionalProperties':False}]}},'$ref':'node.json'}
        artifact=self.compile(schema,128)['artifact']
        for answers,value in [([0],None),([1,0],{'next':None}),([1,1,0],{'next':{'next':None}})]:
            result=self.call(finite.RUNTIME,artifact,answers)
            self.assertEqual(result['value'],value,result)
            self.assertTrue(Draft202012Validator(schema).is_valid(value))

    def test_missing_bundles_duplicate_identifiers_and_invalid_ids(self):
        self.assertEqual(self.compile({'$ref':'https://example.invalid/missing'})['code'],'MISSING_DEPENDENCY')
        duplicate={'$id':'https://example.org/root','$defs':{
            'a':{'$id':'child'},'b':{'$id':'child'}},'const':True}
        self.assertEqual(self.compile(duplicate)['code'],'INVALID_SCHEMA')
        for identifier in ['https://example.org/x#nonempty','bad id','bad%GG']:
            self.assertEqual(self.compile({'$id':identifier,'const':True})['code'],'INVALID_SCHEMA')
