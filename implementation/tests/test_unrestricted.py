"""Unconstrained holes preserve all JSON types and reserve surrounding bytes."""
import unittest
from decimal import Decimal
from implementation.tests import test_finite as finite
from implementation.tests.test_finite import RUNTIME
from implementation.run_semantic_tasks import exact_json
from implementation.probe_generation import probe


class UnrestrictedTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    def call(self,binary,value,other):
        import json,subprocess
        source=self.path/'input.json';source.write_text(exact_json(value))
        if isinstance(other,list):
            target=self.path/'answers.json';target.write_text(exact_json(other));other=str(target)
        result=subprocess.run([str(binary),str(source),str(other)],capture_output=True,text=True)
        self.assertIn(result.returncode,[0,1,2],result.stderr)
        return json.loads(result.stdout,parse_float=Decimal)
    compile=finite.Pipeline.compile

    def test_all_json_types_and_exact_numbers(self):
        values=[None,True,False,0,-12,Decimal('1e400'),Decimal('0.12345678901234567890123456789'),
                'é\\text',[],{},[1,{'a':[False,None]}]]
        for schema in [True,{}, {'description':'Free value'}]:
            for value in values:
                case=dict(id='all-json-types',schema=schema,task='',source='',max_output_bytes=1000)
                self.assertTrue(probe(case,value)['accepted_value'],value)

    def test_budget_prunes_types_and_reserves_array_suffix(self):
        artifact=self.compile(True,2)['artifact']
        decision=self.call(RUNTIME,artifact,[])
        self.assertEqual(decision['options'],[{'type':t} for t in ['number','string','array','object']])
        self.assertEqual(self.call(RUNTIME,artifact,[2])['value'],[])
        artifact=self.compile(True,3)['artifact']
        self.assertEqual(self.call(RUNTIME,artifact,[2,1,'7'])['value'],[7])
        self.assertEqual(self.call(RUNTIME,artifact,[2,1,'77'])['code'],'MODEL_OUTPUT_INVALID')

    def test_declared_nesting_limit_removes_containers_without_a_dead_end(self):
        artifact=self.compile(True,1000)['artifact']
        depth=artifact['max_unconstrained_nesting']
        self.assertEqual(depth,128)
        answers=[value for _ in range(depth) for value in [4,1]]
        decision=self.call(RUNTIME,artifact,answers)
        self.assertEqual(decision['options'],[{'type':t} for t in ['number','string','boolean','null']])
        self.assertEqual(decision['unconstrained_nesting'],depth)
        result=self.call(RUNTIME,artifact,answers+[0,'0'])
        self.assertEqual(result['status'],'success')
        value=result['value']
        for _ in range(depth):
            self.assertEqual(len(value),1);value=value[0]
        self.assertEqual(value,0)

    def test_composite_values_use_only_structural_and_scalar_holes(self):
        from implementation.live_pilot import execute
        from implementation.probe_generation import steer
        target={'nested':[1,None,True,'x',{}]}
        decisions=[]
        def provider(packet,decision):
            decisions.append(decision)
            if decision.get('response_codec')=='json_value_text':
                self.assertEqual(decision.get('role'),'additional_field_key')
            self.assertNotEqual(decision.get('response_codec'),'json_object_text')
            return dict(wire=exact_json(steer(target,decision)))
        result=execute(dict(id='structured-json',schema=True,task='',source='',max_output_bytes=1000),provider)
        self.assertEqual(result['result']['value'],target)
        self.assertTrue(any(d.get('role')=='json_type' for d in decisions))
        self.assertTrue(any(d['kind']=='COUNT' for d in decisions))

    def test_numeric_profile_applies_to_unrestricted_descendants(self):
        profile=dict(significant_digits=2,min_order=-2,max_order=2)
        for schema in [True,{'type':'object'},{'type':'array'}]:
            values=([Decimal('0.12'),Decimal('0.123'),Decimal('1e400')] if schema is True else
                    [{'n':Decimal('0.12')},{'n':Decimal('0.123')},{'n':Decimal('1e400')}] if schema['type']=='object' else
                    [[Decimal('0.12')],[Decimal('0.123')],[Decimal('1e400')]])
            case=dict(id='bounded-free-numbers',schema=schema,task='',source='',max_output_bytes=1000,numeric_profile=profile)
            for value,expected in zip(values,[True,False,False]):
                self.assertEqual(probe(case,value)['accepted_value'],expected,(schema,value))
        from implementation.tests.test_numeric_profile import NumericProfileTests
        compiled=NumericProfileTests.compile(self,True,1,profile)['artifact']
        decision=self.call(RUNTIME,compiled,[])
        self.assertIn('byte_dfa',decision)
        self.assertEqual(self.call(RUNTIME,compiled,['0'])['value'],0)
        closed=NumericProfileTests.compile(self,{'type':'string'},10,profile)['artifact']
        self.assertEqual(closed['unconstrained_number']['op'],'number')

    def test_invalid_duplicates_and_exact_budget(self):
        artifact=self.compile(True,1)['artifact']
        self.assertEqual(self.call(RUNTIME,artifact,['0'])['value'],0)
        for wire in ['null','01','true false','{"a":0,"a":1}','[1,]','"\\ud800"']:
            self.assertEqual(self.call(RUNTIME,artifact,[wire])['code'],'MODEL_OUTPUT_INVALID')
        artifact=self.compile(True,1000)['artifact']
        for wire in ['{"x":{"a":0,"\\u0061":1}}','[{"a":0,"a":1}]']:
            self.assertEqual(self.call(RUNTIME,artifact,[wire])['code'],'MODEL_OUTPUT_INVALID')
        self.assertEqual(self.compile(True,0)['code'],'NO_INSTANCE_WITHIN_LIMITS')

    def test_undeclared_required_key_and_suffix_reservation(self):
        schema={'type':'object','required':['id']}
        artifact=self.compile(schema,8)['artifact']
        decision=self.call(RUNTIME,artifact,[])
        self.assertEqual(decision['path'],'/id');self.assertEqual(decision['max_value_bytes'],1)
        self.assertEqual(self.call(RUNTIME,artifact,['3'])['value'],{'id':3})
        self.assertEqual(self.compile(dict(schema,additionalProperties=False))['code'],'UNSATISFIABLE_SCHEMA')
        # Required inferred slots are excluded from extra keys too.
        artifact=self.compile(schema,100)['artifact']
        self.assertEqual(self.call(RUNTIME,artifact,['3','{"id":4}'])['code'],'MODEL_OUTPUT_INVALID')

    def test_model_packet_and_probe_roundtrip(self):
        for schema,value in [(True,{'nested':[1,None]}),({'type':'array'},[1,{'x':True}]),
                             ({'type':'object','required':['id']},{'id':3})]:
            case=dict(id='free',schema=schema,task='Extract supplied facts',source='',max_output_bytes=1000)
            self.assertTrue(probe(case,value)['accepted_value'])
