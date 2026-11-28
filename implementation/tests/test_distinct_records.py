"""Whole-value uniqueness, canonical Unicode, and bounded cyclic domains."""
import itertools
import json
import unittest
from implementation.tests import test_finite as finite
from implementation.tests import test_numeric_profile as numeric
from implementation.tests.test_profile_benchmark_reachability import canonical_reference


class DistinctRecordTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=numeric.NumericProfileTests.compile
    profile=numeric.NumericProfileTests.profile

    def test_shared_id_optional_nested_fields_and_every_small_ordering(self):
        item={'type':'object','additionalProperties':False,'properties':{
            'meta':{'type':'object','additionalProperties':False,'properties':{'flag':{'type':'boolean'}}},
            'id':{'const':'same'}},'required':['id']}
        values=[{'id':'same'},{'id':'same','meta':{}},{'id':'same','meta':{'flag':False}},{'id':'same','meta':{'flag':True}}]
        schema=dict(type='array',items=item,uniqueItems=True,minItems=0,maxItems=2)
        for budget in [2,15,30,50,80]:
            artifact=self.compile(schema,budget)['artifact'];pending=[[]];actual=set()
            while pending:
                answers=pending.pop();result=self.call(finite.RUNTIME,artifact,answers)
                if result['status']=='success':
                    actual.add(canonical_reference(result['value']));continue
                self.assertEqual(result['status'],'need_input',result)
                if result['kind']=='COUNT':choices=range(result['min_count'],result['max_count']+1)
                else:
                    self.assertEqual(result['response_codec'],'json_value_text')
                    choices=[canonical_reference(v) for v in values if canonical_reference(v) not in result['excluded_wires'] and len(canonical_reference(v).encode())<=result['max_value_bytes']]
                    self.assertTrue(choices)
                pending.extend(answers+[value] for value in choices)
            expected={canonical_reference(list(v)) for n in range(3) for v in itertools.permutations(values,n)}
            expected={wire for wire in expected if len(wire.encode())<=budget}
            self.assertEqual(actual,expected)

    def test_canonical_keys_aliases_and_same_id_different_record(self):
        item={'type':'object','additionalProperties':False,'properties':{'x':{'type':'boolean'},'id':{'const':'same'}},'required':['id','x']}
        schema=dict(type='array',items=item,uniqueItems=True,minItems=2,maxItems=2)
        artifact=self.compile(schema)['artifact']
        a='{"id":"same","x":true}';b='{"id":"same","x":false}'
        self.assertEqual(self.call(finite.RUNTIME,artifact,[a,b])['status'],'success')
        for second in [a,'{"x":true,"id":"same"}']:
            self.assertEqual(self.call(finite.RUNTIME,artifact,[a,second])['code'],'MODEL_OUTPUT_INVALID')
        schema['items']={'anyOf':[item,dict(item,properties=dict(reversed(list(item['properties'].items()))))]}
        schema['minItems']=schema['maxItems']=3
        self.assertEqual(self.compile(schema)['code'],'NO_INSTANCE_WITHIN_LIMITS')

    def test_cyclic_unicode_string_capacity_and_alias_rejection(self):
        schema=dict(type='array',items=dict(type='string',minLength=1),uniqueItems=True,minItems=2,maxItems=2)
        artifact=self.compile(schema,10)['artifact']
        for values,valid in [(['"a"','"é"'],True),(['"a"','"a"'],False),(['"a"','"😀"'],False),(['"a"','"\\u00e9"'],False)]:
            result=self.call(finite.RUNTIME,artifact,values)
            self.assertEqual(result['status']=='success',valid,result)
        self.assertLess(len(artifact['plan']['item']['transitions']),150,'Byte budget must not unroll the DFA')
        schema['items']={'type':'string','maxLength':0}
        self.assertEqual(self.compile(schema)['code'],'NO_INSTANCE_WITHIN_LIMITS')

    def test_del_encoding_matches_scalar_regex_and_record_paths(self):
        for schema,answers in [({'enum':['\x7f']},[]),({'type':'string','pattern':'^\x7f$'},['\x7f'])]:
            artifact=self.compile(schema,3)['artifact']
            result=self.call(finite.RUNTIME,artifact,answers)
            self.assertEqual(result['value'],'\x7f');self.assertEqual(result['output_bytes'],3)
        schema={'type':'array','uniqueItems':True,'minItems':1,'maxItems':1,'items':{'type':'object','additionalProperties':False,'properties':{'\x7f':{'const':'\x7f'}},'required':['\x7f']}}
        value={'\x7f':'\x7f'};wire=canonical_reference(value)
        artifact=self.compile(schema,len(wire.encode())+2)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[wire])['value'],[value])

    def test_live_record_hole_uses_exact_dfa_instead_of_syntax_fallback(self):
        from unittest.mock import patch
        from implementation.live_comparison import HoleMasks
        masks=object.__new__(HoleMasks)
        masks.make_native=lambda spec,tokens,decision:spec
        decision=dict(kind='VALUE',response_codec='json_value_text',max_value_bytes=20,
                      domain_max_bytes=30,byte_dfa={'transitions':[[1]],'accepting':[False,True]})
        with patch('implementation.live_comparison.BaselineMask',side_effect=AssertionError('Syntax-only fallback')):
            spec,kind=masks.make_value(decision,10)
        self.assertEqual(kind,'native_dfa')
        self.assertEqual(spec['byte_dfa'],decision['byte_dfa'])
