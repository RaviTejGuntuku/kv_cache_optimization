"""General positional construction: every feasible length/value remains available."""
import itertools
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.run_semantic_tasks import exact_json, property_schema


class TupleConstruction(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def test_small_languages_and_budget_boundaries(self):
        schemas=[
            {'type':'array','prefixItems':[{'enum':['a','long']},{'type':'boolean'}],'items':False},
            {'type':'array','prefixItems':[{'enum':['a','long']}],'items':{'type':'boolean'},'minItems':1,'maxItems':3},
            {'type':'array','prefixItems':[{'type':'boolean'},False],'items':True},
        ]
        candidates=[list(v) for n in range(4) for v in itertools.product(['a','long',True],repeat=n)]
        for schema in schemas:
            validator=Draft202012Validator(schema)
            for value in candidates:
                size=len(exact_json(value).encode())
                for budget in [size-1,size,40]:
                    case=dict(id='tuple',schema=schema,task='',source='',max_output_bytes=budget)
                    with self.subTest(schema=schema,value=value,budget=budget):
                        self.assertEqual(probe(case,value)['accepted_value'],
                                         validator.is_valid(value) and size<=budget)

    def test_suffix_reservation_and_prompt_schema(self):
        schema={'type':'array','prefixItems':[{'enum':['a','long'],'description':'label'},
                                             {'const':'tail','description':'sentinel'}],
                'items':False,'minItems':2}
        self.assertEqual(self.call(finite.RUNTIME,self.compile(schema,12)['artifact'],[])['value'],['a','tail'])
        artifact=self.compile(schema,15)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1])['value'],['long','tail'])
        self.assertEqual(property_schema(schema,'/1')['description'],'sentinel')
        self.assertFalse(property_schema(schema,'/2'))
        self.assertEqual(self.compile(schema,11)['code'],'NO_INSTANCE_WITHIN_LIMITS')

    def test_empty_prefix_positions_limits_and_open_tail(self):
        schema={'type':'array','prefixItems':[False],'items':True}
        self.assertEqual(self.call(finite.RUNTIME,self.compile(schema)['artifact'],[])['value'],[])
        self.assertEqual(self.compile(dict(schema,minItems=1))['code'],'UNSATISFIABLE_SCHEMA')
        schema={'type':'array','prefixItems':[{'type':'string','minLength':10}],'items':False}
        self.assertEqual(self.call(finite.RUNTIME,self.compile(schema,2)['artifact'],[])['value'],[])
        self.assertEqual(self.compile(dict(schema,minItems=1),2)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        schema={'type':'array','prefixItems':[{'const':'a'}],'minItems':2,'maxItems':2}
        case=dict(id='open-tail',schema=schema,task='',source='',max_output_bytes=20)
        self.assertTrue(probe(case,['a',{'x':True}])['accepted_value'])
        self.assertFalse(probe(case,['bad',0])['accepted_value'])

    def test_forbidden_combinations_and_corrupt_artifact(self):
        base={'type':'array','prefixItems':[{'type':'boolean'}]}
        allowed=dict(base,items=False,uniqueItems=False,minContains=100,maxContains=0)
        self.assertEqual(self.compile(allowed)['status'],'compiled')
        for extra in [{'uniqueItems':True},{'contains':{'const':True}}]:
            self.assertEqual(self.compile(dict(base,**extra))['code'],'UNSUPPORTED_COMBINATION')
        artifact=self.compile(dict(base,items=False))['artifact']
        artifact['plan']['max_items']=2
        self.assertEqual(self.call(finite.RUNTIME,artifact,[])['code'],'INVALID_ARTIFACT')

    def test_nullable_tuple_preserves_nonarray_alternatives(self):
        schema={'type':['array','null'],'prefixItems':[{'enum':['a','long']}],
                'items':False,'minItems':1}
        validator=Draft202012Validator(schema)
        for value in [None,[],['a'],['long'],['a',True],False]:
            size=len(exact_json(value).encode())
            for budget in [size-1,size,40]:
                case=dict(id='nullable-tuple',schema=schema,task='',source='',max_output_bytes=budget)
                self.assertEqual(probe(case,value)['accepted_value'],validator.is_valid(value) and size<=budget)
        schema['prefixItems']=[{'type':'string','minLength':20}]
        self.assertEqual(self.call(finite.RUNTIME,self.compile(schema,4)['artifact'],[])['value'],None)

    def test_array_only_assertions_do_not_constrain_other_types(self):
        schema={'type':['boolean','null'],'prefixItems':[False],'items':False,
                'minItems':10,'maxItems':0,'uniqueItems':True,'contains':False}
        case=dict(id='nonarray',schema=schema,task='',source='',max_output_bytes=10)
        for value in [True,False,None,[],1]:
            self.assertEqual(probe(case,value)['accepted_value'],Draft202012Validator(schema).is_valid(value))
