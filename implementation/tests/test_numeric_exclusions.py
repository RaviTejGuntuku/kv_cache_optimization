"""Finite numeric subtraction preserves semantic values and canonical uniqueness."""
from decimal import Decimal
import unittest
from implementation.tests import test_finite as finite
from implementation.tests import test_numeric_profile as numeric


class NumericExclusionTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    profile=numeric.NumericProfileTests.profile
    compile=numeric.NumericProfileTests.compile
    wires=numeric.NumericProfileTests.wires
    expected=numeric.NumericProfileTests.expected

    def test_complete_small_profile_languages(self):
        for schema in [
            {'type':'number','not':{'enum':[0,1,2,0.1]}},
            {'type':'number','minimum':-1,'maximum':1,'multipleOf':0.1,'not':{'enum':[-0.1,0,0.1]}},
            {'type':'integer','minimum':-4,'maximum':4,'not':{'enum':[-2,0,2,2.5,True,'1']}},
        ]:
            result=self.compile(schema)
            self.assertEqual(result['status'],'compiled',result)
            wires=self.wires(result['artifact']['plan'])
            self.assertEqual({Decimal(w) for w in wires},self.expected(schema))
            self.assertEqual(result['artifact']['plan']['min_bytes'],min(map(len,wires)))

    def test_numeric_aliases_and_neighbors(self):
        schema={'type':'number','not':{'enum':[1,0.1,0]}}
        artifact=self.compile(schema)['artifact']
        for wire,valid in [('1',False),('1.0',False),('1e0',False),('10e-1',False),
                           ('0.1',False),('1e-1',False),('0',False),('-0',False),
                           ('-1',True),('1.1',True),('0.11',True),('2',True)]:
            result=self.call(finite.RUNTIME,artifact,[wire])
            self.assertEqual(result['status']=='success',valid,(wire,result))

    def test_canonical_distinct_capacity_keeps_exclusions(self):
        item={'type':'integer','minimum':1,'maximum':3,'not':{'const':2}}
        schema={'type':'array','items':item,'uniqueItems':True,'minItems':2,'maxItems':2}
        artifact=self.compile(schema)['artifact']
        for answers in [['1','3'],['3','1']]:
            self.assertEqual(self.call(finite.RUNTIME,artifact,answers)['value'],list(map(int,answers)))
        for answers in [['1','2'],['2','3'],['1','1.0']]:
            self.assertEqual(self.call(finite.RUNTIME,artifact,answers)['code'],'MODEL_OUTPUT_INVALID')
        self.assertEqual(self.compile(dict(schema,minItems=3,maxItems=3))['code'],'NO_INSTANCE_WITHIN_LIMITS')

    def test_large_integer_exclusion_is_exact(self):
        value=9007199254740993
        schema={'type':'integer','minimum':value-1,'maximum':value+1,'not':{'const':value}}
        artifact=self.compile(schema,profile=dict(significant_digits=17,min_order=15,max_order=16))['artifact']
        for n in [value-1,value,value+1]:
            result=self.call(finite.RUNTIME,artifact,[str(n)])
            self.assertEqual(result['status']=='success',n!=value,(n,result))

    def test_empty_profile_and_irrelevant_exclusions(self):
        self.assertEqual(self.compile({'type':'integer','minimum':1,'maximum':2,'not':{'enum':[1,2]}})['code'],
                         'NO_INSTANCE_WITHIN_LIMITS')
        self.assertEqual(self.compile({'type':'number','minimum':0.001,'maximum':0.001,'not':{'const':1}})['code'],
                         'NO_INSTANCE_WITHIN_LIMITS')
        schema={'type':'number','minimum':0,'maximum':1,'not':{'enum':['x',None,False,1000]}}
        artifact=self.compile(schema)['artifact']
        self.assertEqual({Decimal(w) for w in self.wires(artifact['plan'])},self.expected(schema))


    def test_mixed_type_union_keeps_unrelated_values(self):
        from implementation.probe_generation import probe
        from implementation.schema_validation import validator_for
        schema={'type':['number','string','null'],'not':{'enum':[1,'x',None]}}
        case=dict(id='mixed-exclusion',schema=schema,task='',source='',max_output_bytes=100,
                  numeric_profile=self.profile)
        for value in [0,1,2,'x','z',None,False]:
            self.assertEqual(probe(case,value)['accepted_value'],validator_for(schema).is_valid(value),value)


    def test_unprofiled_primitives_fail_cleanly_without_changing_representation(self):
        for kind in ['number','integer']:
            result=finite.Pipeline.compile(self,{'type':kind,'not':{'const':1}})
            self.assertEqual(result['code'],'CONSTRUCTION_UNAVAILABLE')
        for schema in [{'type':'number','not':{'enum':[None,False,{},'x']}},
                       {'type':'integer','not':{'const':0.1}}]:
            artifact=finite.Pipeline.compile(self,schema)['artifact']
            self.assertEqual(artifact['plan']['op'],'number')
            self.assertEqual(self.call(finite.RUNTIME,artifact,['1e3'])['value'],1000)
        schema={'type':'integer','minimum':1,'maximum':3,'not':{'const':2}}
        artifact=finite.Pipeline.compile(self,schema)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,['3'])['value'],3)
        self.assertEqual(self.call(finite.RUNTIME,artifact,['2'])['code'],'MODEL_OUTPUT_INVALID')
