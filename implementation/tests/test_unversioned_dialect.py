"""The admitted unversioned fragment agrees across all supported draft families."""
import json
import unittest
from jsonschema import Draft4Validator, Draft6Validator, Draft7Validator, Draft201909Validator, Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe


class PortableUnversioned(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def test_original_control11_and_cross_draft_instances(self):
        root=finite.ROOT.parent
        manifest=json.loads((root/'experiments/specs/structured_generation_headroom/suite44/tasks.json').read_text())
        task=next(t for t in manifest if t['task_id']=='benchmark-control-11')
        schema=json.loads((root/task['schema_path']).read_text())
        result=self.compile(schema)
        self.assertEqual(result['status'],'compiled',result)
        self.assertEqual(result['artifact']['source_schema'],schema)
        self.assertEqual(result['artifact']['source_dialect_profile'],'portable-common-v2')
        validators=[v(schema) for v in [Draft4Validator,Draft6Validator,Draft7Validator,Draft201909Validator,Draft202012Validator]]
        for value in [{'name':'project'}, {'name':'project','tags':'a','directory':'src'},
                      {'name':'project','extra':1}, {}, {'name':3}, {'name':'project','tags':[]}, 'project']:
            valid=validators[0].is_valid(value)
            self.assertTrue(all(v.is_valid(value)==valid for v in validators))
            outcome=probe(dict(id='portable-control11',schema=schema,task='',source='',max_output_bytes=200),value)
            self.assertEqual(outcome['accepted_value'],valid,(value,outcome))

    def test_version_sensitive_features_still_need_a_pin(self):
        for fragment in [{'type':'integer'}, {'const':'x'}, {'items':[{}]},
                         {'required':[]}, {'$ref':'#/properties/x'},
                         {'properties':{'x':False}}, {'minimum':0,'exclusiveMinimum':True}]:
            result=self.compile({'$schema':'http://json-schema.org/schema',**fragment})
            self.assertIn(result['code'],['UNSUPPORTED_DIALECT','INVALID_SCHEMA'])
        # Annotation payloads must not be mistaken for schemas.
        result=self.compile({'$schema':'http://json-schema.org/schema','type':'string',
                             'default':{'$ref':'bad','type':'integer'}})
        self.assertEqual(result['status'],'compiled')

    def test_shared_assertions_agree_with_every_admitted_draft(self):
        cases=[
            ({'type':'number','minimum':0,'maximum':1,'multipleOf':0.25},[-1,0,0.25,0.5,1,2,True,'0']),
            ({'type':'array','items':{'enum':['a','b']},'minItems':1,'maxItems':2,'uniqueItems':True},
             [[],['a'],['a','b'],['b','a'],['a','a'],['c']]),
            ({'type':'object','patternProperties':{'^x_':{'type':'boolean'}},
              'additionalProperties':False,'minProperties':1,'maxProperties':2},
             [{},{'x_a':True},{'x_a':True,'x_b':False},{'x_a':0},{'other':True}]),
            ({'oneOf':[{'type':'null'},{'type':'string','minLength':1}]},[None,'','x',True]),
            ({'allOf':[{'type':'string','minLength':2},{'maxLength':3}]},['','a','ab','abc','abcd',None]),
            ({'enum':['x',{'flag':True},[1,2]]},['x','y',{'flag':True},{'flag':False},[1,2],[2,1]]),
            ({'type':['null','boolean']},[None,True,False,0,'x']),
            ({'type':'boolean','not':{'enum':[False]}},[True,False,None])]
        for fragment,values in cases:
            schema={'$schema':'https://json-schema.org/schema',**fragment}
            validators=[]
            for validator in [Draft4Validator,Draft6Validator,Draft7Validator,Draft201909Validator,Draft202012Validator]:
                validator.check_schema(schema);validators.append(validator(schema))
            from implementation.run_semantic_tasks import compile_schema, exact_json
            source=self.path/'portable.json';source.write_text(exact_json(schema))
            profile=dict(significant_digits=4,min_order=-4,max_order=4)
            result=compile_schema(source,128,profile)
            self.assertEqual(result['status'],'compiled',result)
            for value in values:
                expected=validators[0].is_valid(value)
                self.assertTrue(all(v.is_valid(value)==expected for v in validators),(schema,value))
                actual=probe(dict(id='portable-common',schema=schema,task='',source='',max_output_bytes=128,numeric_profile=profile),value)
                self.assertEqual(actual['accepted_value'],expected,(schema,value,actual))

    def test_portable_enum_requires_cross_draft_schema_validity(self):
        for values in [[],[1,1.0],[{'a':1,'b':2},{'b':2,'a':1}]]:
            result=self.compile({'$schema':'https://json-schema.org/schema','enum':values})
            self.assertIn(result['code'],['UNSUPPORTED_DIALECT','INVALID_SCHEMA'])
