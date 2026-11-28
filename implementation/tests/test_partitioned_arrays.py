"""Nonfinite contains arrays: native reachability and independent validation."""
import itertools
import json
import unittest
from jsonschema import Draft202012Validator, Draft7Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.run_semantic_tasks import compile_schema


class PartitionedArrays(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check(self,schema,candidates,budget=100,profile=None):
        path=self.path/'schema.json';path.write_text(json.dumps(schema))
        compiled=compile_schema(path,budget,profile)
        self.assertEqual(compiled['status'],'compiled',compiled)
        oracle=Draft7Validator(schema) if 'draft-07' in schema.get('$schema','') else Draft202012Validator(schema)
        case=dict(id='partitioned-array',schema=schema,task='',source='',max_output_bytes=budget)
        if profile:case['numeric_profile']=profile
        for value in candidates:
            result=probe(case,value)
            self.assertEqual(result['accepted_value'],oracle.is_valid(value) and len(finite.canonical(value).encode())<=budget,(value,result))
        return compiled['artifact']

    def test_every_small_array_and_budget_boundary(self):
        schema={'type':'array','items':{'type':'string'},'contains':{'const':'a'},'minContains':1,'maxContains':2,'maxItems':3}
        candidates=[list(xs) for n in range(4) for xs in itertools.product(['a','b','xx'],repeat=n)]
        for budget in [5,9,15]:self.check(schema,candidates,budget)

    def test_every_json_type_in_other_partition(self):
        schema={'type':'array','contains':{'const':'a'},'minContains':1,'maxContains':1,'maxItems':3}
        candidates=[['a'],['b'],[],['a','a'],['a','a','x']]
        for value in [None,True,0,1.5,{},[],{'x':['a']},['a'],'b','é']:
            candidates += [['a',value],[value,'a']]
        self.check(schema,candidates)
        self.check({'type':'array','items':{'type':['string','null']},'contains':{'enum':['a','bb']},'maxItems':3},
                   [['a'],[None,'bb'],['c',None],['a',1],['a','bb','a']])

    def test_empty_partitions_and_infeasible_bounds(self):
        schema={'type':'array','items':{'type':'string','pattern':'^[ab]$'},'contains':{'enum':['a','b']},'maxContains':2,'maxItems':4}
        self.check(schema,[[],['a'],['a','b'],['b','b'],['a','b','a']])
        schema={'type':'array','items':{'type':'string','pattern':'^[ab]$'},'contains':{'const':'z'},'minContains':0,'maxItems':2}
        self.check(schema,[[],['a'],['b','a'],['z'],['a','b','a']])
        schema['minContains']=1
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')
        schema={'type':'array','items':{'type':'string'},'contains':{'const':'long'},'minContains':2}
        self.assertEqual(self.compile(schema,14)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        self.check(schema,[['long','long']],15)
        schema={'type':'array','items':{'type':'string'},'contains':{'enum':['a'],'type':'number'},'minContains':0,'maxItems':2}
        self.check(schema,[[],['a'],['b'],['a','b']])

    def test_original_stac_schema(self):
        manifest=json.loads((finite.ROOT.parent/'docs/development_suite/manifest.json').read_text())
        schema=next(c['schema'] for c in manifest['cases'] if c['case_id']=='D19')
        url=schema['definitions']['stac_extensions']['properties']['stac_extensions']['contains']['const']
        base={'type':'Feature','properties':None,'assets':{},'stac_extensions':[url]}
        candidates=[base,dict(base,stac_extensions=[]),dict(base,stac_extensions=['other']),
                    dict(base,stac_extensions=[None,url,{'anything':[1,True]}]),
                    dict(base,type='Wrong'),dict(base,properties={}),dict(base,collection=4)]
        self.check(schema,candidates,8192,dict(significant_digits=16,min_order=-12,max_order=12))

    def test_unsupported_numeric_predicate_is_not_false_infeasibility(self):
        schema={'type':'array','contains':{'const':10000},'minContains':0}
        path=self.path/'numeric-predicate.json';path.write_text(json.dumps(schema))
        result=compile_schema(path,100,dict(significant_digits=1,min_order=0,max_order=0))
        self.assertEqual(result['code'],'CONSTRUCTION_UNAVAILABLE',result)

    def test_corrupt_partition_cost_rejected(self):
        schema={'type':'array','items':{'type':'string'},'contains':{'const':'a'}}
        artifact=self.compile(schema)['artifact']
        artifact['plan']['other_item']['min_bytes']=0
        self.assertEqual(self.call(finite.RUNTIME,artifact,[])['code'],'INVALID_ARTIFACT')
