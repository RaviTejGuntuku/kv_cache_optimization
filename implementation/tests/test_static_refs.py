import unittest
from implementation.tests import test_finite as finite
from implementation.tests.test_finite import RUNTIME


class StaticReferenceTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def test_aliases_and_repeated_independent_values(self):
        schema={'$defs':{'a':{'enum':['x','y']},'alias':{'$ref':'#/$defs/a'}},
                'type':'object','properties':{'left':{'$ref':'#/$defs/alias'},'right':{'$ref':'#/$defs/a'}},
                'required':['left','right'],'additionalProperties':False}
        artifact=self.compile(schema)['artifact']
        self.assertEqual(artifact['source_schema'],schema)
        for a in range(2):
            for b in range(2):
                self.assertEqual(self.call(RUNTIME,artifact,[a,b])['value'],{'left':['x','y'][a],'right':['x','y'][b]})

    def test_pointer_escapes_and_missing_targets(self):
        schema={'$defs':{'a/b~c':{'const':'yes'}},'type':'array','items':{'$ref':'#/$defs/a~1b~0c'},'minItems':1,'maxItems':1}
        self.assertEqual(self.call(RUNTIME,self.compile(schema)['artifact'],[])['value'],['yes'])
        self.assertEqual(self.compile({'$ref':'#/missing'})['code'],'MISSING_DEPENDENCY')
        self.assertEqual(self.compile({'$ref':'#/bad~2escape'})['code'],'INVALID_SCHEMA')
        self.assertEqual(self.compile({'$ref':'#anchor'})['code'],'MISSING_DEPENDENCY')

    def test_cycles_siblings_and_hidden_composition(self):
        self.assertEqual(self.compile({'$ref':'#'})['code'],'CONSTRUCTION_UNAVAILABLE')
        schema={'$defs':{'x':{'type':'string'}},'type':'object','properties':{'x':{'$ref':'#/$defs/x','minLength':4}}}
        self.assertEqual(self.compile(schema)['status'],'compiled')
        schema={'$defs':{'x':{'anyOf':[{'const':'a'},{'const':'b'}]}},'oneOf':[{'$ref':'#/$defs/x'}]}
        self.assertEqual(self.compile(schema)['code'],'UNSUPPORTED_COMBINATION')
        schema={'$defs':{'x':{'type':'object','properties':{'y':{'anyOf':[{'const':'a'},{'const':'b'}]}},'required':['y'],'additionalProperties':False}},'oneOf':[{'type':'string'},{'$ref':'#/$defs/x'}]}
        self.assertEqual(self.call(RUNTIME,self.compile(schema)['artifact'],[1,0])['value'],{'y':'a'})

    def test_root_reference_allows_definition_and_resource_metadata(self):
        schema={'$schema':'https://json-schema.org/draft/2020-12/schema',
                '$id':'urn:example:colors', '$defs':{'color':{'enum':['red','blue']}},
                '$ref':'#/$defs/color', 'description':'Pick a color'}
        artifact=self.compile(schema)['artifact']
        self.assertEqual(artifact['source_schema'],schema)
        self.assertEqual(self.call(RUNTIME,artifact,[0])['value'],'red')
        self.assertEqual(self.call(RUNTIME,artifact,[1])['value'],'blue')
        schema['$schema']='http://json-schema.org/draft-07/schema#'
        artifact=self.compile(schema)['artifact']
        self.assertEqual(artifact['source_schema'],schema)
        self.assertEqual(self.call(RUNTIME,artifact,[1])['value'],'blue')
        schema['$schema']='https://json-schema.org/draft/2020-12/schema'
        schema['const']='red'
        self.assertEqual(self.call(RUNTIME,self.compile(schema)['artifact'],[])['value'],'red')

    def test_named_anchor_aliases_are_compile_time_only(self):
        from implementation.probe_generation import probe
        from jsonschema import Draft202012Validator
        schema={'$id':'urn:test:anchors', '$defs':{
            'colors':{'$anchor':'_Color-1.v2','enum':['red','blue']},
            'alias':{'$anchor':'alias','$ref':'#_Color-1.v2'}},
            'type':'object','properties':{'left':{'$ref':'#alias'},'right':{'$ref':'#_Color-1.v2'}},
            'required':['left','right'],'additionalProperties':False}
        artifact=self.compile(schema)['artifact']
        self.assertEqual(artifact['source_schema'],schema)
        self.assertNotIn('$ref',str(artifact['plan']))
        case=dict(id='anchors',schema=schema,task='',source='',max_output_bytes=100)
        for left in ['red','blue','bad']:
            for right in ['red','blue','bad']:
                value=dict(left=left,right=right)
                self.assertEqual(probe(case,value)['accepted_value'],Draft202012Validator(schema).is_valid(value))

    def test_anchor_names_duplicates_and_opaque_payloads(self):
        for name in ['', '1bad', 'bad/name', '#bad', 'é']:
            self.assertEqual(self.compile({'$anchor':name,'const':True})['code'],'INVALID_SCHEMA')
        duplicate={'$defs':{'a':{'$anchor':'same'},'b':{'$anchor':'same'}},'const':True}
        self.assertEqual(self.compile(duplicate)['code'],'INVALID_SCHEMA')
        schema={'$defs':{'a':{'$anchor':'real','const':'yes'}},'$ref':'#real',
                'default':{'$anchor':'real'},'examples':[{'$anchor':3}],
                'x-metadata':{'$anchor':'real'}}
        self.assertEqual(self.call(RUNTIME,self.compile(schema)['artifact'],[])['value'],'yes')
        schema={'$defs':{'a':{'const':{'$anchor':'hidden'}}},'$ref':'#hidden'}
        self.assertEqual(self.compile(schema)['code'],'MISSING_DEPENDENCY')

    def test_resource_boundaries_and_cycles_are_not_reinterpreted(self):
        schema={'$defs':{'inner':{'$id':'other.json','$anchor':'local','const':'wrong'},
                         'outer':{'$anchor':'local','const':'right'}},'$ref':'#local'}
        self.assertEqual(self.call(RUNTIME,self.compile(schema)['artifact'],[])['value'],'right')
        schema={'$anchor':'loop','$ref':'#loop'}
        self.assertEqual(self.compile(schema)['code'],'CONSTRUCTION_UNAVAILABLE')
        schema={'$schema':'http://json-schema.org/draft-07/schema#',
                '$defs':{'x':{'$anchor':'legacy','const':'x'}},'$ref':'#legacy'}
        self.assertEqual(self.compile(schema)['code'],'MISSING_DEPENDENCY')

    def test_uri_encoded_pointer_fragments_decode_once_before_pointer_escapes(self):
        from urllib.parse import quote
        from implementation.probe_generation import probe
        from jsonschema import Draft202012Validator
        for name in ['a b','a/b','a~b','a+b','%2F','é','雪','', '#']:
            pointer='/$defs/'+name.replace('~','~0').replace('/','~1')
            for reference in ['#'+quote(pointer,safe='/')]:
                schema={'$defs':{name:{'enum':['yes','no']}},'$ref':reference}
                case=dict(id='encoded-reference',schema=schema,task='',source='',max_output_bytes=100)
                for value in ['yes','no','bad']:
                    with self.subTest(name=name,reference=reference,value=value):
                        self.assertEqual(probe(case,value)['accepted_value'],Draft202012Validator(schema).is_valid(value))
            # The installed referencing oracle classifies an encoded leading
            # slash as an anchor. Check this representation against the known
            # target directly, without claiming an independent oracle result.
            encoded={'$defs':{name:{'enum':['yes','no']}},'$ref':'#'+quote(pointer,safe='')}
            artifact=self.compile(encoded)['artifact']
            for index,value in enumerate(['yes','no']):
                self.assertEqual(self.call(RUNTIME,artifact,[index])['value'],value)
            self.assertEqual(self.call(RUNTIME,artifact,[2])['code'],'MODEL_OUTPUT_INVALID')
        schema={'$defs':{'a':{'b':{'const':'nested'}},'a/b':{'const':'literal'}},
                '$ref':'#/$defs/a%2Fb'}
        self.assertEqual(self.call(RUNTIME,self.compile(schema)['artifact'],[])['value'],'nested')

    def test_encoded_anchors_invalid_escapes_and_alias_cycles(self):
        schema={'$defs':{'x':{'$anchor':'name','const':'yes'}},'$ref':'#%6Eame'}
        self.assertEqual(self.call(RUNTIME,self.compile(schema)['artifact'],[])['value'],'yes')
        for reference in ['#/%','#/%0','#/%GG','#/%FF','#/%ED%A0%80','#/%C0%AF']:
            self.assertEqual(self.compile({'$ref':reference})['code'],'INVALID_SCHEMA')
        schema={'$defs':{'x':{'$ref':'#/%24defs/x'}},'$ref':'#/$defs/x'}
        self.assertEqual(self.compile(schema)['code'],'CONSTRUCTION_UNAVAILABLE')

    def test_pointer_cannot_bypass_nested_resource_scope(self):
        from jsonschema import Draft202012Validator, Draft7Validator
        for legacy in [False,True]:
            definitions='definitions' if legacy else '$defs'
            schema={'$id':'https://example.org/root', definitions:{
                'target':{'const':'root'}, 'child':{'$id':'child',
                definitions:{'target':{'const':'child'}},
                'properties':{'value':{'$ref':'#/'+definitions+'/target'}}}},
                '$ref':'#/'+definitions+'/child/properties/value'}
            if legacy:schema['$schema']='http://json-schema.org/draft-07/schema#'
            validator=(Draft7Validator if legacy else Draft202012Validator)(schema)
            self.assertTrue(validator.is_valid('child'))
            self.assertFalse(validator.is_valid('root'))
            self.assertEqual(self.call(RUNTIME,self.compile(schema)['artifact'],[])['value'],'child')
        # A definition named "$id" is not itself a resource declaration.
        schema={'$defs':{'$id':{'const':'named-id'},'other':{'const':'other'}},'$ref':'#/$defs/$id'}
        self.assertEqual(self.call(RUNTIME,self.compile(schema)['artifact'],[])['value'],'named-id')
