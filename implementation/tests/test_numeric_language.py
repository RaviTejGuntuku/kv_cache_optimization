"""Constructive numeric domains, exact bounds, and exponent budget preservation."""
from decimal import Decimal
import json
import unittest
from implementation.tests import test_finite as finite
from implementation.schema_validation import validator_for
from implementation.mask_client import MaskClient


class NumericLanguageTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def accepts(self,plan,wire):
        state=0
        for byte in wire.encode():
            if byte>=128:return False
            state=plan['transitions'][state][byte]
            if state<0:return False
        return plan['accepting'][state]

    def test_bounded_integer_language_matches_independent_oracle(self):
        for lower,upper in [(-12,23),(0,30),(100,800),(-80,-10),(-1,0)]:
            schema=dict(type='integer',minimum=lower,maximum=upper)
            result=self.compile(schema);self.assertEqual(result['status'],'compiled',result)
            plan=result['artifact']['plan'];oracle=validator_for(schema)
            for coefficient in range(-90,91):
                for exponent in range(3):
                    wire=str(coefficient)+(f'e{exponent}' if exponent else '')
                    value=Decimal(wire)
                    # Negative zero and redundant zero exponents have canonical 0.
                    if coefficient==0 and exponent:continue
                    self.assertEqual(self.accepts(plan,wire),oracle.is_valid(value),(schema,wire))
            for value in [lower,upper]:
                response=self.call(finite.RUNTIME,result['artifact'],[str(value)])
                self.assertEqual(response['status'],'success',response)
                self.assertEqual(response['value'],value)

    def test_integer_rounding_and_infeasible_intervals(self):
        result=self.compile(dict(type='integer',exclusiveMinimum=-1.2,exclusiveMaximum=3.1))
        self.assertEqual([n for n in range(-3,6) if self.accepts(result['artifact']['plan'],str(n))],[-1,0,1,2,3])
        self.assertEqual(self.compile(dict(type='integer',minimum=0.1,maximum=0.2))['code'],'UNSATISFIABLE_SCHEMA')
        self.assertEqual(self.compile(dict(type='integer',minimum=0,maximum=3,multipleOf=0.5))['status'],'compiled')
        self.assertEqual(self.compile(dict(type='integer',minimum=0,maximum=3,multipleOf=2))['code'],'CONSTRUCTION_UNAVAILABLE')

    def test_one_sided_integer_domains_match_oracle(self):
        for keyword in ['minimum','maximum','exclusiveMinimum','exclusiveMaximum']:
            for bound in [-123,-1.2,0,1.2,123]:
                schema={'type':'integer',keyword:bound}
                compiled=self.compile(schema)
                self.assertEqual(compiled['status'],'compiled',compiled)
                plan=compiled['artifact']['plan'];oracle=validator_for(schema)
                for coefficient in [-124,-123,-12,-2,-1,0,1,2,12,123,124]:
                    for exponent in [0,1,2,3,10,100]:
                        if coefficient==0 and exponent:continue
                        wire=str(coefficient)+(f'e{exponent}' if exponent else '')
                        self.assertEqual(self.accepts(plan,wire),oracle.is_valid(Decimal(wire)),(schema,wire))

    def test_zero_sided_real_and_integer_domains(self):
        for integer in [False,True]:
            for key,inclusive in [('minimum',True),('exclusiveMinimum',False),('maximum',True),('exclusiveMaximum',False)]:
                schema={'type':'integer' if integer else 'number',key:0}
                plan=self.compile(schema)['artifact']['plan'];oracle=validator_for(schema)
                wires=['0','1','-1','12','-12','1e100','-1e100']
                if not integer:wires+=['0.01','-0.01','1e-10000','-1e-10000','1.00e-3']
                for wire in wires:
                    self.assertEqual(self.accepts(plan,wire),oracle.is_valid(Decimal(wire)),(schema,wire))
                response=self.call(finite.RUNTIME,self.compile(schema)['artifact'],['-1' if key.endswith('Maximum') or key=='maximum' else '1'])
                self.assertEqual(response['status'],'success',response)

    def test_short_exponent_form_preserves_tight_byte_budget(self):
        schema=dict(type='integer',minimum=1000,maximum=1000)
        artifact=self.compile(schema,3)['artifact']
        self.assertEqual(artifact['plan']['min_bytes'],3)
        result=self.call(finite.RUNTIME,artifact,['1e3'])
        self.assertEqual(result['value'],1000)
        self.assertEqual(result['output_bytes'],3)
        self.assertTrue(validator_for(schema).is_valid(result['value']))
        self.assertEqual(self.compile(schema,2)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        huge=dict(type='integer',minimum=10**20,maximum=10**20)
        self.assertEqual(self.call(finite.RUNTIME,self.compile(huge,4)['artifact'],['1e20'])['value'],10**20)

    def test_numeric_dfa_native_mask_and_reserved_completion(self):
        plan=self.compile(dict(type='integer',minimum=100,maximum=1200))['artifact']['plan']
        vocab=['1e3','1000','99','12e2','1201','100','EOS']
        path=self.path/'vocab.json';path.write_text(json.dumps(dict(vocabulary=vocab,eos_id=6)))
        with MaskClient(path) as client:
            self.assertEqual(client.command(op='compile',id='numeric',spec=dict(kind='dfa',byte_dfa=plan,max_value_bytes=8))['status'],'compiled')
            state=client.command(op='start',id='n',domain='numeric',max_tokens=2,max_value_bytes=3)
            self.assertEqual(state['allowed'],[0,5])
            state=client.command(op='accept',id='n',token=0,position=state['position'],generation=state['generation'])
            self.assertEqual(state['allowed'],[6])
            state=client.command(op='accept',id='n',token=6,position=state['position'],generation=state['generation'])
            self.assertEqual(state['status'],'complete')
