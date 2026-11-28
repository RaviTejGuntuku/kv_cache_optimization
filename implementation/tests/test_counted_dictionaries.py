"""Property counts reserve distinct keys and values, including tight byte budgets."""
import copy
import itertools
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe

class CountedDictionaries(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check(self,schema,candidates,budgets):
        validator=Draft202012Validator(schema)
        for budget in budgets:
            feasible=[v for v in candidates if validator.is_valid(v) and len(finite.canonical(v).encode())<=budget]
            compiled=self.compile(schema,budget)
            if not feasible:
                self.assertEqual(compiled['status'],'error',compiled)
                self.assertIn(compiled['code'],['NO_INSTANCE_WITHIN_LIMITS','UNSATISFIABLE_SCHEMA'])
                continue
            self.assertEqual(compiled['status'],'compiled',compiled)
            for value in candidates:
                actual=probe(dict(id='counted-dictionary',schema=schema,task='',source='',max_output_bytes=budget),value)
                self.assertEqual(actual['accepted_value'],value in feasible,(budget,value,actual))

    def test_every_finite_key_subset_and_order(self):
        schema={'type':'object','propertyNames':{'enum':['a','bbbb','cccccc']},
                'additionalProperties':{'const':0},'minProperties':1,'maxProperties':2}
        values=[dict.fromkeys(keys,0) for n in range(4)
                for keys in itertools.permutations(['a','bbbb','cccccc'],n)]
        values += [{'a':1},{'other':0}]
        self.check(schema,values,[2,7,10,13,18,30])

    def test_required_values_reserve_optional_entries(self):
        schema={'type':'object','properties':{'n':{'type':'string','minLength':1}},
                'patternProperties':{'^x_':{'type':'boolean'}},
                'propertyNames':{'enum':['n','x_a','o','long']},'additionalProperties':{'type':'null'},
                'required':['n'],'minProperties':3,'maxProperties':3}
        values=[]
        for text,x,o,long in itertools.product(['a','aaaa'],[None,True,False],[False,True],[False,True]):
            value={'n':text}
            if x is not None:value['x_a']=x
            if o:value['o']=None
            if long:value['long']=None
            values.append(value)
        self.check(schema,values,[2,26,30,40])

    def test_open_keys_and_maximum_stop(self):
        schema={'type':'object','patternProperties':{'^x':{'const':True}},
                'additionalProperties':{'const':None},'minProperties':2,'maxProperties':2}
        self.check(schema,[{}, {'x':True}, {'x':True,'a':None}, {'a':None,'bb':None},
                           {'a':None,'bb':None,'c':None}, {'x':None,'a':None}], [19,30])
        artifact=self.compile({'type':'object','maxProperties':0},2)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[])['value'],{})

    def test_impossible_counts_and_metadata(self):
        schema={'type':'object','propertyNames':{'enum':['a','bbbb']},
                'additionalProperties':{'const':0},'minProperties':2,'maxProperties':2}
        self.assertEqual(self.compile(schema,15)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        self.assertEqual(self.compile(dict(schema,minProperties=3,maxProperties=3))['code'],
                         'NO_INSTANCE_WITHIN_LIMITS')
        artifact=self.compile(schema,16)['artifact']
        self.assertEqual(artifact['plan']['min_bytes'],16)
        for field in ['minimum','maximum','saturation','capacities']:
            bad=copy.deepcopy(artifact)
            counts=bad['plan']['property_counts']
            if field=='capacities':counts[field][0][0]+=1
            else:counts[field]=-1
            self.assertEqual(self.call(finite.RUNTIME,bad,[])['code'],'INVALID_ARTIFACT')
        self.assertEqual(self.compile(dict(schema,required=['a','bbbb'],maxProperties=1))['code'],
                         'UNSATISFIABLE_SCHEMA')

    def test_key_hole_budget_retains_every_completable_order(self):
        schema={'type':'object','propertyNames':{'enum':['a','bbbb','cccccc']},
                'additionalProperties':{'const':0},'minProperties':2,'maxProperties':2}
        artifact=self.compile(schema,16)['artifact']
        request=self.call(finite.RUNTIME,artifact,[])
        self.assertEqual(request['role'],'additional_field_key')
        self.assertEqual(request['max_value_bytes'],6)
        for answers in [['"a"','"bbbb"'],['"bbbb"','"a"']]:
            self.assertEqual(self.call(finite.RUNTIME,artifact,answers)['value'],{'a':0,'bbbb':0})
        self.assertEqual(self.call(finite.RUNTIME,artifact,['"cccccc"'])['code'],'MODEL_OUTPUT_INVALID')
