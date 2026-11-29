"""Exhaustive small numeric profiles, checked against an independent validator."""
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from implementation.schema_validation import validator_for
from implementation.tests.test_finite import COMPILER,RUNTIME
from implementation.run_semantic_tasks import parse_json


class NumericProfileTests(unittest.TestCase):
    profile=dict(significant_digits=2,min_order=-2,max_order=2)

    def compile(self,schema,budget=8192,profile=None):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'schema';path.write_text(json.dumps(schema))
            proc=subprocess.run([str(COMPILER),str(path),str(budget),json.dumps(profile or self.profile)],capture_output=True,text=True)
            self.assertIn(proc.returncode,[0,1],proc.stderr)
            return json.loads(proc.stdout)

    def wires(self,dfa):
        pending=[(0,'')];result=[]
        while pending:
            state,wire=pending.pop()
            if dfa['accepting'][state]:result.append(wire)
            pending.extend((target,wire+chr(byte)) for byte,target in enumerate(dfa['transitions'][state]) if target>=0)
        return result

    def expected(self,schema):
        oracle=validator_for(parse_json(json.dumps(schema)))
        return {Decimal(c).scaleb(e) for c in range(-99,100) for e in range(-3,3)
                if (c==0 or -2 <= Decimal(c).scaleb(e).adjusted() <= 2) and oracle.is_valid(Decimal(c).scaleb(e))}

    def test_complete_profile_domains(self):
        schemas=[
            dict(type='number',minimum=0,maximum=1),
            dict(type='number',minimum=-1.2,exclusiveMaximum=3.45,multipleOf=0.03),
            dict(type='number',exclusiveMinimum=10,maximum=20,multipleOf=0.125),
            dict(type='number',maximum=0.99),
            dict(type='integer',minimum=-25,maximum=50,multipleOf=0.3),
            dict(type='number'),
        ]
        for schema in schemas:
            compiled=self.compile(schema)
            self.assertEqual(compiled['status'],'compiled',compiled)
            wires=self.wires(compiled['artifact']['plan'])
            self.assertEqual({Decimal(w) for w in wires},self.expected(schema),schema)
            self.assertEqual(compiled['artifact']['plan']['min_bytes'],min(map(len,wires)))
            self.assertLessEqual(max(map(len,wires)),compiled['artifact']['plan']['max_bytes'])
            self.assertEqual(compiled['artifact']['numeric_profile'],self.profile)

    def test_insufficient_profile_is_not_unsatisfiable_schema(self):
        schema=dict(type='number',minimum=0.00001,maximum=0.00001)
        self.assertEqual(self.compile(schema)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        self.assertEqual(self.compile(dict(type='number',minimum=2,maximum=1))['code'],'UNSATISFIABLE_SCHEMA')
        self.assertEqual(self.compile(dict(type='number',minimum=0.03,maximum=0.03),3)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        self.assertEqual(self.compile(dict(type='number',minimum=0.03,maximum=0.03),4)['status'],'compiled')

    def test_runtime_accepts_exact_decimal_and_rejects_neighbor(self):
        artifact=self.compile(dict(type='number',minimum=0,maximum=1,multipleOf=0.03))['artifact']
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'artifact';path.write_text(json.dumps(artifact))
            answers=Path(directory)/'answers'
            for wire,valid in [('0.3',True),('0.30',True),('3e-1',True),('30e-2',True),('0.31',False),('1.02',False)]:
                answers.write_text(json.dumps([wire]))
                result=json.loads(subprocess.run([str(RUNTIME),str(path),str(answers)],capture_output=True,text=True).stdout)
                self.assertEqual(result['status']=='success',valid,(wire,result))

    def test_redundant_fractional_zeros_are_complete_numeric_answers(self):
        profile=dict(significant_digits=16,min_order=-12,max_order=12)
        schemas=[
            ({'type':'number','minimum':1,'maximum':1.2},
             ['1.05','1.050','1.0500','1.000','1.200'], ['1.201','0.999']),
            ({'type':'number','minimum':-1.2,'maximum':-1},
             ['-1.050','-1.200'], ['-1.201','-0.999']),
            ({'type':'number','minimum':0,'maximum':2,'multipleOf':0.05},
             ['1.050','0.000','-0.00'], ['1.051','0.001']),
            ({'type':'integer','minimum':0,'maximum':2},
             ['1.0','2.00','0.0'], ['1.01','2.001']),
        ]
        for schema,valid,invalid in schemas:
            compiled=self.compile(schema,profile=profile)
            self.assertEqual(compiled['status'],'compiled',compiled)
            plan=compiled['artifact']['plan']
            def accepts(wire):
                state=0
                for byte in wire.encode():
                    state=plan['transitions'][state][byte]
                    if state<0:return False
                return plan['accepting'][state]
            for wire in valid:
                self.assertTrue(accepts(wire),(schema,wire))
            for wire in invalid:
                self.assertFalse(accepts(wire),(schema,wire))

    def test_native_mask_allows_eos_after_source_numeric_spelling(self):
        from implementation.mask_client import MaskClient
        profile=dict(significant_digits=16,min_order=-12,max_order=12)
        plan=self.compile({'type':'number','minimum':1,'maximum':1.2},profile=profile)['artifact']['plan']
        with tempfile.TemporaryDirectory() as directory:
            vocab=Path(directory)/'vocab'
            vocab.write_text(json.dumps(dict(vocabulary=['1.050','0','EOS'],eos_id=2)))
            with MaskClient(vocab) as client:
                domain=client.command(op='compile',id='numeric-source',spec=dict(kind='dfa',
                    byte_dfa=dict(transitions=plan['transitions'],accepting=plan['accepting']),max_value_bytes=plan['max_bytes']))
                self.assertEqual(domain['status'],'compiled',domain)
                state=client.command(op='start',id='source',domain='numeric-source',max_tokens=3)
                self.assertIn(0,state['allowed'])
                state=client.command(op='accept',id='source',token=0,position=state['position'],generation=state['generation'])
                self.assertIn(2,state['allowed'],'The source spelling must be allowed to end without changing its value')
                state=client.command(op='accept',id='source',token=2,position=state['position'],generation=state['generation'])
                self.assertEqual(state['status'],'complete',state)
                self.assertEqual(state['wire'],'1.050')

    def test_production_integer_suffix_divisibility(self):
        profile=dict(significant_digits=16,min_order=-12,max_order=12)
        # Broad integer domains formerly distinguished every prefix modulo
        # 10^k, even when k trailing zero digits erase those distinctions.
        cases=[
            ({'type':'integer','minimum':0},
             ['1234567890123','1234567890123.000','1234567890123000e-3'],
             ['1234567890123.001','-1','10000000000000']),
            ({'type':'integer','minimum':1000,'maximum':9999,'multipleOf':30},
             ['1020.000','9990','1020000e-3'],
             ['1000','1010.000','9999','990','10020']),
        ]
        for schema,valid,invalid in cases:
            compiled=self.compile(schema,profile=profile)
            self.assertEqual(compiled['status'],'compiled',compiled)
            plan=compiled['artifact']['plan']
            def accepts(wire):
                state=0
                for byte in wire.encode():
                    state=plan['transitions'][state][byte]
                    if state<0:return False
                return plan['accepting'][state]
            for wire in valid:self.assertTrue(accepts(wire),(schema,wire))
            for wire in invalid:self.assertFalse(accepts(wire),(schema,wire))

    def test_large_exponent_bounds_do_not_expand_for_clipping(self):
        schema=dict(type='number',minimum=0,maximum=1)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'schema';path.write_text('{"type":"number","minimum":1e-100000,"maximum":1e100000}')
            p=subprocess.run([str(COMPILER),str(path),'8192',json.dumps(self.profile)],capture_output=True,text=True)
            result=json.loads(p.stdout)
        self.assertEqual(result['status'],'compiled',result)
        self.assertEqual({Decimal(w) for w in self.wires(result['artifact']['plan'])},{v for v in self.expected(dict(type='number')) if v>0})

    def test_profile_empty_branches_do_not_remove_live_alternatives(self):
        empty=dict(type='number',minimum=0.00001,maximum=0.00001)
        live={'type':'boolean'}
        for kind in ['anyOf','oneOf']:
            self.assertEqual(self.compile({kind:[empty,live]})['status'],'compiled')
            self.assertEqual(self.compile({kind:[empty,False]})['code'],'NO_INSTANCE_WITHIN_LIMITS')
        self.assertEqual(self.compile({'allOf':[empty,False]})['code'],'UNSATISFIABLE_SCHEMA')
        obj=dict(type='object',additionalProperties=False,properties={'amount':empty})
        self.assertEqual(self.compile(obj)['status'],'compiled')
        obj['required']=['amount']
        self.assertEqual(self.compile(obj)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        obj=dict(type='object',additionalProperties=False,properties={'on':{'type':'boolean'},'amount':empty},required=['on'],
                 **{'if':{'properties':{'on':{'const':True}}},'then':{'required':['amount']}})
        self.assertEqual(self.compile(obj)['status'],'compiled')
        obj.pop('if');obj.pop('then');obj['dependentRequired']={'on':['amount']}
        self.assertEqual(self.compile(obj)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        self.assertEqual(self.compile(dict(type='array',items=empty,contains=empty))['code'],'NO_INSTANCE_WITHIN_LIMITS')

    def test_numeric_assertions_do_not_constrain_null_branch(self):
        schema={'type':['number','null'],'minimum':0.00001,'maximum':0.00001}
        compiled=self.compile(schema)
        self.assertEqual(compiled['status'],'compiled',compiled)
        self.assertEqual(compiled['artifact']['plan']['op'],'finite')

    def test_normal_forms_keep_shortest_value_spellings(self):
        profile=dict(significant_digits=3,min_order=-4,max_order=4)
        for value,spelling in [(Decimal('1000'),'1e3'),(Decimal('0.00123'),'123e-5'),(Decimal('-12.3'),'-12.3')]:
            schema={'type':'number','minimum':float(value),'maximum':float(value)}
            compiled=self.compile(schema,budget=len(spelling),profile=profile)
            self.assertEqual(compiled['status'],'compiled',compiled)
            wires=self.wires(compiled['artifact']['plan'])
            self.assertIn(spelling,wires)
            self.assertLessEqual(max(map(len,wires)),compiled['artifact']['plan']['max_bytes'])

    def test_handoff_carries_profile_and_bounded_mask_domain(self):
        from implementation.live_pilot import execute
        from implementation.live_comparison import HoleMasks
        from implementation.model_prompt import render_prefix
        from unittest.mock import Mock
        case=dict(id='numeric-profile',schema=dict(type='number',minimum=0,maximum=1,multipleOf=0.03),
                  numeric_profile=self.profile,task='Return 0.3.',source='',max_output_bytes=8192)
        def provider(packet,decision):
            self.assertEqual(packet['generation_limits']['numeric_profile'],self.profile)
            self.assertIn('2 significant decimal digits',render_prefix(packet))
            self.assertLess(decision['domain_max_bytes'],8192)
            masks=object.__new__(HoleMasks);masks.make_native=Mock(return_value='mask')
            masks.make_value(decision,16)
            spec=masks.make_native.call_args.args[0]
            self.assertEqual(spec['max_value_bytes'],decision['domain_max_bytes'])
            return dict(wire='0.3')
        result=execute(case,provider)
        self.assertEqual(result['result']['status'],'success',result)
        self.assertEqual(result['result']['value'],Decimal('0.3'))

    def test_workbench_profile_is_explicit(self):
        from implementation.workbench import Workbench
        w=Workbench();self.addCleanup(w.close)
        data=dict(schema=dict(type='number',minimum=0,maximum=1,multipleOf=0.03))
        self.assertEqual(w.compile(data)['result']['code'],'CONSTRUCTION_UNAVAILABLE')
        r=w.compile(dict(data,numeric_profile=self.profile))
        self.assertEqual(r['packet']['generation_limits']['numeric_profile'],self.profile)
        done=w.answer(dict(session_id=r['session_id'],revision=0,wire='0.3'))
        self.assertEqual(done['result']['status'],'success')

    def test_native_masks_exclude_invalid_multiple_and_unfinishable_prefix(self):
        from implementation.mask_client import MaskClient
        plan=self.compile(dict(type='number',minimum=0,maximum=1,multipleOf=0.03))['artifact']['plan']
        with tempfile.TemporaryDirectory() as directory:
            vocab=Path(directory)/'vocab'
            vocab.write_text(json.dumps(dict(vocabulary=['0.3','0.31','3e','-1','EOS'],eos_id=4)))
            with MaskClient(vocab) as client:
                result=client.command(op='compile',id='numeric',spec=dict(kind='dfa',
                    byte_dfa=dict(transitions=plan['transitions'],accepting=plan['accepting']),max_value_bytes=plan['max_bytes']))
                self.assertEqual(result['status'],'compiled',result)
                state=client.command(op='start',id='short',domain='numeric',max_tokens=2)
                self.assertEqual(state['allowed'],[0],state)
                state=client.command(op='start',id='long',domain='numeric',max_tokens=3)
                self.assertEqual(state['allowed'],[0,2],state)

    def test_huge_bound_union_metadata_survives_native_handoff(self):
        from implementation.run_semantic_tasks import invoke, exact_json
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);schema=root/'schema';artifact=root/'artifact';answers=root/'answers'
            schema.write_text('{"anyOf":[{"type":"number","minimum":0,"maximum":1e100000},{"type":"boolean"}]}')
            compiled=subprocess.run([str(COMPILER),str(schema),'8192',json.dumps(self.profile)],capture_output=True,text=True)
            artifact.write_text(exact_json(parse_json(compiled.stdout)['artifact']))
            answers.write_text('[]')
            decision=invoke(RUNTIME,artifact,answers)
            self.assertEqual(decision.get('kind'),'CHOICE',decision)
            self.assertIn('1e100000',decision['options'][0]['schema_json'])
