"""Finite numeric controllers: exact guard truth and exact prompt handoff."""
import itertools
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.run_semantic_tasks import prompt_packet


class NumericConditionals(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def schema(self):
        return {'type':'object', 'additionalProperties':False,
                'properties':{'code':{'enum':[1,1.0,True,2]},
                              'yes':{'const':'y'},'no':{'const':'n'}},
                'required':['code'], 'if':{'properties':{'code':{'const':1.0}}},
                'then':{'required':['yes']}, 'else':{'required':['no']}}

    def test_exact_guard_equality_and_optional_absence(self):
        for optional, guard_required in itertools.product([False,True],repeat=2):
            schema=self.schema()
            if optional:schema['required']=[]
            if guard_required:schema['if']['required']=['code']
            validator=Draft202012Validator(schema)
            case=dict(id='numeric-guard',schema=schema,task='',source='',max_output_bytes=100)
            for code in [None,1,True,2]:
                for yes,no in itertools.product([False,True],repeat=2):
                    value={} if code is None else {'code':code}
                    if yes:value['yes']='y'
                    if no:value['no']='n'
                    with self.subTest(optional=optional,guard_required=guard_required,value=value):
                        self.assertEqual(probe(case,value)['accepted_value'],validator.is_valid(value))

    def test_large_controller_is_exact_in_prompt_and_committed_context(self):
        huge=9007199254740993
        schema=self.schema()
        schema['properties']['code']={'enum':[huge,huge+1]}
        schema['properties']['yes']={'enum':['a','b']}
        schema['if']['properties']['code']={'const':huge}
        artifact=self.compile(schema)['artifact']
        pending=self.call(finite.RUNTIME,artifact,[])
        packet=prompt_packet(dict(id='exact',schema=schema,task='',source='',max_output_bytes=4096),pending,0)
        self.assertEqual(packet['options'][0]['value'],huge)
        after=self.call(finite.RUNTIME,artifact,[0])
        self.assertEqual(after['committed']['/code']['serialized_json'],str(huge))
        self.assertEqual(after['path'],'/yes')

    def test_structured_controller_remains_outside_policy(self):
        schema=self.schema();schema['properties']['code']={'enum':[{},[]]}
        self.assertEqual(self.compile(schema)['code'],'CONSTRUCTION_UNAVAILABLE')

    def test_optional_controller_outside_profile_keeps_absence(self):
        from implementation.run_semantic_tasks import compile_schema,exact_json
        schema=self.schema();schema['required']=[]
        schema['properties']['code']={'const':12}
        schema['if']['properties']['code']={'const':12}
        path=self.path/'schema.json'
        profile=dict(significant_digits=1,min_order=0,max_order=0)
        path.write_text(exact_json(schema))
        artifact=compile_schema(path,4096,profile)['artifact']
        result=self.call(finite.RUNTIME,artifact,[0])
        self.assertEqual(result['value'],{'yes':'y'})
        schema['if']['required']=['code'];schema['else']=False
        path.write_text(exact_json(schema))
        self.assertEqual(compile_schema(path,4096,profile)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        schema['required']=['code'];schema['properties']['code']={'enum':[1,12]}
        path.write_text(exact_json(schema))
        self.assertEqual(compile_schema(path,4096,profile)['code'],'NO_INSTANCE_WITHIN_LIMITS')
