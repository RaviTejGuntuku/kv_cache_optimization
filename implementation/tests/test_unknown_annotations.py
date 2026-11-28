"""Unknown names are annotations; unsupported standard assertions stay visible."""
import json
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe

class UnknownAnnotations(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def test_unknown_values_are_opaque_and_do_not_add_constraints(self):
        schema={'type':'string','nullable':True,'evaluation_config':'string_semantic',
                'parameters':{'$dynamicRef':'bad','items':17}}
        compiled=self.compile(schema)
        self.assertEqual(compiled['status'],'compiled',compiled)
        self.assertEqual(compiled['artifact']['source_schema'],schema)
        case=dict(id='annotation',schema=schema,task='',source='',max_output_bytes=32)
        self.assertTrue(probe(case,'text')['accepted_value'])
        self.assertFalse(probe(case,None)['accepted_value'])
        # An unknown-only object is an unconstrained schema, not a record type.
        schema={'parameters':{'required':['x']}}
        case=dict(case,schema=schema)
        for value in [None,3,'text',{},[]]:self.assertTrue(probe(case,value)['accepted_value'],value)

    def test_known_assertions_and_vocabularies_are_not_silently_dropped(self):
        for schema in [{'type':'object','anyOf':[{'properties':{'x':True}},{'properties':{'y':True}}],
                        'unevaluatedProperties':False},
                       {'$vocabulary':{'https://example.org/custom':True},'const':'x'}]:
            self.assertEqual(self.compile(schema)['status'],'error',schema)
        self.assertEqual(self.compile({'type':'string','minLength':2,'maxLength':1})['code'],'UNSATISFIABLE_SCHEMA')
        schema={'type':'object','properties':{'x':True},'propertyNames':{'pattern':'^x$'}}
        case=dict(id='enforced-key-filter',schema=schema,task='',source='',max_output_bytes=32)
        for value in [{},{'x':True},{'y':True}]:
            self.assertEqual(probe(case,value)['accepted_value'],Draft202012Validator(schema).is_valid(value))

    def test_reference_annotation_is_not_a_sibling_assertion(self):
        schema={'$defs':{'v':{'const':'yes'}},'$ref':'#/$defs/v','evaluation_config':{'anything':True}}
        artifact=self.compile(schema)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[])['value'],'yes')
        schema['const']='no'
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')

    def test_supplemental_original_schemas_with_annotation_payloads(self):
        manifest=json.loads((finite.ROOT.parent/'docs/development_suite/manifest.json').read_text())
        for task in manifest['cases']:
            if task['case_id'] not in ['D16','D18']:continue
            compiled=self.compile(task['schema'])
            self.assertEqual(compiled['status'],'compiled',(task['case_id'],compiled))
            for fixture in task['fixtures']:
                schema=task['schema']
                for key in fixture['schema_pointer'].split('/')[1:]:
                    schema=schema[key.replace('~1','/').replace('~0','~')]
                valid=Draft202012Validator(schema).is_valid(fixture['instance'])
                self.assertEqual(valid,fixture['expected_valid'])
                case=dict(id=task['case_id'],schema=schema,task='',source='',max_output_bytes=8192)
                self.assertEqual(probe(case,fixture['instance'])['accepted_value'],valid,task['case_id'])

    def test_content_vocabulary_does_not_decode_or_assert_instance_contents(self):
        schema={'type':'string','contentEncoding':'base64','contentMediaType':'application/json',
                'contentSchema':{'type':'object','required':['x']}}
        case=dict(id='content',schema=schema,task='',source='',max_output_bytes=64)
        for value in ['not base64','{}','',None]:
            self.assertEqual(probe(case,value)['accepted_value'],Draft202012Validator(schema).is_valid(value),value)
        self.assertEqual(self.compile(schema)['artifact']['source_schema'],schema)
