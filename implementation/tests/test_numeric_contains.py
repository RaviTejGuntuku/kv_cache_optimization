"""Numeric contains partitions preserve counts, values and exact spellings."""
import itertools
import json
import unittest
from implementation.tests import test_finite as finite
from implementation.tests import test_numeric_profile as numeric
from implementation.probe_generation import probe
from implementation.schema_validation import validator_for
from implementation.run_semantic_tasks import parse_json


class NumericContainsTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=numeric.NumericProfileTests.compile
    profile=numeric.NumericProfileTests.profile
    wires=numeric.NumericProfileTests.wires

    def test_complete_partition_wire_languages(self):
        from decimal import Decimal
        for predicate in [{'minimum':0},{'exclusiveMinimum':0,'maximum':0.3},
                          {'multipleOf':0.3},{'type':'integer'},
                          {'type':['integer','string']},{'not':{'enum':[0,0.1]}},
                          {'enum':[0,0.1,True,'red']},{'const':0.1}]:
            item={'type':'number','minimum':-1,'maximum':1}
            schema={'type':'array','items':item,'contains':predicate,
                    'minItems':2,'maxItems':2,'minContains':1,'maxContains':1}
            result=self.compile(schema)
            self.assertEqual(result['status'],'compiled', {k:v for k,v in result.items() if k!='artifact'})
            plan=result['artifact']['plan']
            oracle=validator_for(parse_json(json.dumps(predicate)))
            base=set(self.wires(self.compile(item)['artifact']['plan']))
            matching=set(self.wires(plan['matching_item']))
            other=set(self.wires(plan['other_item']))
            self.assertFalse(matching & other)
            self.assertEqual(matching | other,base)
            self.assertTrue(all(oracle.is_valid(Decimal(w)) for w in matching))
            self.assertTrue(all(not oracle.is_valid(Decimal(w)) for w in other))

    def test_every_small_count_and_order(self):
        for low,high in [(0,0),(0,1),(1,1),(1,2),(2,2)]:
            schema={'type':'array','items':{'type':'integer','minimum':0,'maximum':3},
                    'contains':{'minimum':2},'minContains':low,'maxContains':high,'maxItems':2}
            case=dict(id='numeric-matching',schema=schema,task='',source='',max_output_bytes=40,
                      numeric_profile=self.profile)
            oracle=validator_for(schema)
            for n in range(3):
                for value in itertools.product(range(4),repeat=n):
                    value=list(value)
                    self.assertEqual(probe(case,value)['accepted_value'],oracle.is_valid(value),value)

    def test_runtime_rejects_wrong_partition_values(self):
        schema={'type':'array','items':{'type':'number','minimum':0,'maximum':2},
                'contains':{'minimum':1},'minItems':2,'maxItems':2,'minContains':1,'maxContains':1}
        artifact=self.compile(schema)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,'1','0.5'])['value'],[1,0.5])
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,'1','2'])['code'],'MODEL_OUTPUT_INVALID')
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,'0.9'])['code'],'MODEL_OUTPUT_INVALID')

    def test_unreachable_predicates_and_profile_limits(self):
        base={'type':'array','items':{'type':'number','minimum':0,'maximum':2},'maxItems':2}
        for predicate in [{'minimum':3},{'type':'string'},{'minimum':10000}]:
            schema=dict(base,contains=predicate)
            self.assertEqual(self.compile(schema)['code'],'NO_INSTANCE_WITHIN_LIMITS')
            self.assertEqual(self.compile(dict(schema,minContains=0))['status'],'compiled')

    def test_required_numeric_record_field(self):
        schema={'type':'array','items':{'type':'object','properties':{
                    'score':{'type':'number','minimum':0,'maximum':1},'label':{'type':'string'}},
                    'required':['score','label'],'additionalProperties':False},
                'contains':{'properties':{'score':{'minimum':0.5}},'required':['score']},
                'minItems':2,'maxItems':2,'minContains':1,'maxContains':1}
        case=dict(id='numeric-record',schema=schema,task='',source='',max_output_bytes=200,
                  numeric_profile=self.profile)
        for value,valid in [([{'score':0.7,'label':'high'},{'score':0.2,'label':'low'}],True),
                            ([{'score':0.2,'label':'low'},{'score':0.7,'label':'high'}],True),
                            ([{'score':0.7,'label':'high'},{'score':0.8,'label':'also high'}],False)]:
            self.assertEqual(probe(case,value)['accepted_value'],valid)
