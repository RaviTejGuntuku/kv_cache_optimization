"""Counted records preserve all field/value choices with feasible completion."""
import copy
import unittest
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.schema_validation import validator_for


class ObjectCountTests(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile
    enumerate = finite.Pipeline.enumerate
    assert_language = finite.Pipeline.assert_language

    def test_complete_finite_languages_and_budget_boundaries(self):
        base={'type':'object','additionalProperties':False,
              'properties':{'a':{'enum':['x','long']},'b':{'type':'boolean'},'é':{'const':None}}}
        for required in [[],['a'],['a','b']]:
            for low,high in [(0,0),(0,1),(1,1),(1,2),(2,3),(3,3),(4,4),(2,1)]:
                schema=dict(base,required=required,minProperties=low,maxProperties=high)
                with self.subTest(required=required,low=low,high=high):
                    self.assert_language(schema,[2,9,15,24,40])

    def test_nonfinite_values_reserve_future_required_count(self):
        schema={'type':'object','additionalProperties':False,'minProperties':2,'maxProperties':2,
                'properties':{'a':{'type':'string'},'b':{'type':'string'},'c':{'type':'string'}}}
        values=[{}, {'a':'x'}, {'a':'','b':''}, {'a':'abc','c':'x'},
                {'b':'abc','c':'x'}, {'a':'long'*5,'b':''}, {'a':'','b':'','c':''}]
        for budget in [15,16,20,80]:
            for value in values:
                case=dict(id='counts',schema=schema,task='',source='',max_output_bytes=budget)
                expected=validator_for(schema).is_valid(value) and len(finite.canonical(value).encode())<=budget
                self.assertEqual(probe(case,value)['accepted_value'],expected,(budget,value))

    def test_closed_key_filtering_empty_fields_and_nonobject_types(self):
        schema={'type':'object','additionalProperties':False,'minProperties':1,
                'propertyNames':{'pattern':'^[a-z]+$'},
                'properties':{'a':{'type':'boolean'},'NO':{'type':'boolean'},'never':False}}
        artifact=self.compile(schema)['artifact']
        self.assertEqual(self.enumerate(artifact),{'{"a":false}','{"a":true}'})
        self.assertEqual(self.compile(dict(schema,minProperties=2))['code'],'UNSATISFIABLE_SCHEMA')
        schema={'type':['object','null'],'additionalProperties':False,'minProperties':1}
        self.assertEqual(self.call(finite.RUNTIME,self.compile(schema)['artifact'],[])['value'],None)
        self.assertEqual(self.call(finite.RUNTIME,self.compile({'type':'object','additionalProperties':False,
                            'maxProperties':0})['artifact'],[])['value'],{})

    def test_invalid_artifact_costs_and_counts_are_rejected(self):
        schema={'type':'object','additionalProperties':False,'minProperties':1,
                'properties':{'a':{'type':'boolean'},'b':{'type':'boolean'}}}
        artifact=self.compile(schema)['artifact']
        for mutate in [lambda p:p['completion_costs'][0].__setitem__(0,0),
                       lambda p:p.__setitem__('min_properties',-1),
                       lambda p:p.__setitem__('max_properties',3),
                       lambda p:p.__setitem__('open',True),
                       lambda p:p['slots'][0].__setitem__('requires',[0])]:
            broken=copy.deepcopy(artifact);mutate(broken['plan'])
            self.assertEqual(self.call(finite.RUNTIME,broken,[])['code'],'INVALID_ARTIFACT')

    def test_no_exponential_subset_plan_and_explicit_unsupported_cases(self):
        schema={'type':'object','additionalProperties':False,'minProperties':10,'maxProperties':20,
                'properties':{f'k{i}':{'type':'boolean'} for i in range(30)}}
        plan=self.compile(schema)['artifact']['plan']
        self.assertEqual(plan['op'],'counted_object')
        self.assertEqual(len(plan['slots']),30)
        self.assertEqual(sum(map(len,plan['completion_costs'])),31*31)
        for extra in [{'dependentRequired':{'k0':['k1']}}]:
            self.assertEqual(self.compile(dict(schema,**extra))['code'],'CONSTRUCTION_UNAVAILABLE')
