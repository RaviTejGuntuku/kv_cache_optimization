"""Native distinct numeric construction: complete small languages and failures."""
import itertools
import json
import subprocess
import unittest
from implementation.tests import test_finite as finite
from implementation.tests import test_numeric_profile as numeric


class DistinctNumericTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    profile=numeric.NumericProfileTests.profile
    compile=numeric.NumericProfileTests.compile

    def test_every_small_distinct_array_and_budget_is_preserved(self):
        schema=dict(type='array',items=dict(type='integer',minimum=8,maximum=11),uniqueItems=True,minItems=0,maxItems=3)
        domain=['8','9','10','11']
        for budget in range(2,11):
            compiled=self.compile(schema,budget)
            self.assertEqual(compiled['status'],'compiled',compiled)
            plan=compiled['artifact'];pending=[[]];actual=set()
            while pending:
                answers=pending.pop();result=self.call(finite.RUNTIME,plan,answers)
                if result['status']=='success':
                    actual.add(json.dumps(result['value'],separators=(',',':')));continue
                self.assertEqual(result['status'],'need_input',result)
                if result['kind']=='COUNT':choices=range(result['min_count'],result['max_count']+1)
                else:
                    self.assertEqual(result['response_codec'],'json_number_text')
                    choices=[value for value in domain if value not in result['excluded_wires'] and len(value)<=result['max_value_bytes']]
                    self.assertTrue(choices,'Every offered prefix must have a completion')
                pending.extend(answers+[value] for value in choices)
            expected={json.dumps(list(values),separators=(',',':')) for n in range(4) for values in itertools.permutations(range(8,12),n)}
            expected={wire for wire in expected if len(wire)<=budget}
            self.assertEqual(actual,expected,budget)

    def test_capacity_duplicate_alias_and_forged_histogram(self):
        schema=dict(type='array',items=dict(type='integer',minimum=1,maximum=2),uniqueItems=True,minItems=3)
        self.assertEqual(self.compile(schema)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        schema['minItems']=schema['maxItems']=2
        artifact=self.compile(schema)['artifact']
        for answers in [['1','1'],['1','1.0'],['1','1e0']]:
            self.assertEqual(self.call(finite.RUNTIME,artifact,answers)['code'],'MODEL_OUTPUT_INVALID')
        self.assertEqual(self.call(finite.RUNTIME,artifact,['2','1'])['value'],[2,1])
        artifact['plan']['capacity_by_length'][1]+=1
        self.assertEqual(self.call(finite.RUNTIME,artifact,[])['code'],'INVALID_ARTIFACT')

    def test_exponent_spelling_keeps_large_values_within_tight_budget(self):
        schema=dict(type='array',items=dict(type='integer',minimum=1000,maximum=1000),uniqueItems=True,minItems=1,maxItems=1)
        profile=dict(significant_digits=2,min_order=0,max_order=4)
        artifact=self.compile(schema,5,profile)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,['1e3'])['value'],[1000])
        self.assertEqual(self.call(finite.RUNTIME,artifact,['1000'])['code'],'MODEL_OUTPUT_INVALID')

    def test_native_mask_handoff_chooses_fresh_values_without_retry(self):
        from implementation.live_pilot import execute
        from implementation.mask_client import MaskClient
        case=dict(id='distinct-handoff',schema=dict(type='array',minItems=2,maxItems=2,uniqueItems=True,
                  items=dict(type='integer',minimum=1,maximum=3)),task='Generate two distinct integers.',source='',
                  max_output_bytes=7,numeric_profile=self.profile)
        vocabulary=['1','2','3','EOS'];path=self.path/'handoff-vocab.json'
        path.write_text(json.dumps(dict(vocabulary=vocabulary,eos_id=3)))
        exclusions=[]
        with MaskClient(path) as client:
            def provider(packet,decision):
                identity=str(len(exclusions));exclusions.append(decision['excluded_wires'])
                if identity=='0':
                    client.command(op='compile',id='domain',spec=dict(kind='dfa',byte_dfa=decision['byte_dfa'],max_value_bytes=decision['domain_max_bytes']))
                state=client.command(op='start',id=identity,domain='domain',max_tokens=2,
                                     max_value_bytes=decision['max_value_bytes'],excluded_wires=decision['excluded_wires'])
                while state['status']=='pending':
                    token=min(state['allowed'])
                    state=client.command(op='accept',id=identity,token=token,position=state['position'],generation=state['generation'])
                self.assertEqual(state['status'],'complete')
                return dict(wire=state['wire'])
            result=execute(case,provider)
        self.assertEqual(result['result']['value'],[1,2])
        self.assertTrue(result['schema_valid'])
        self.assertEqual(exclusions,[[],['1']])
