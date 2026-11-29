"""Finite string exclusions compiled to native regular value holes."""
import itertools
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe


class StringExclusions(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check(self,schema,values,budget=100):
        result=self.compile(schema,budget)
        self.assertEqual(result['status'],'compiled',result)
        validator=Draft202012Validator(schema)
        case=dict(id='finite-string-exclusion',schema=schema,task='',source='',max_output_bytes=budget)
        for value in values:
            actual=probe(case,value)
            expected=validator.is_valid(value) and len(finite.canonical(value).encode())<=budget
            self.assertEqual(actual['accepted_value'],expected,(value,actual))
        return result['artifact']

    def test_unbounded_strings_unicode_and_escaping(self):
        excluded=['','a','ab','é','😀','\n','"','\\','\x7f']
        schema={'type':'string','not':{'enum':excluded}}
        values=excluded+['b','abc','éx','😀x','\n\n','\x00','x"','x\\']+[None,1,{},[]]
        artifact=self.check(schema,values)
        self.assertEqual(artifact['plan']['min_bytes'],3)
        # The reported base regex is real JSON Schema syntax, not an internal label.
        self.assertEqual(self.call(finite.RUNTIME,artifact,[])['schema_constraints']['pattern'],'')
        # An excluded decoded value is rejected by native execution.
        self.assertEqual(self.call(finite.RUNTIME,artifact,['a'])['code'],'MODEL_OUTPUT_INVALID')

    def test_regular_intersection_and_empty_language(self):
        values=[''.join(chars) for n in range(4) for chars in itertools.product('ab',repeat=n)]
        schema={'type':'string','pattern':'^[ab]{0,3}$','not':{'enum':['','a','ab','bbb']}}
        self.check(schema,values+['c','é'])
        schema={'type':'string','pattern':'^[ab]$','not':{'enum':['a','b']}}
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')

    def test_lengths_budget_and_nonstring_exclusions(self):
        schema={'type':'string','minLength':1,'maxLength':2,'not':{'enum':['a','ab',None,1,False]}}
        self.check(schema,['','a','b','ab','aa','é','😀','abc',None,1])
        self.assertEqual(self.compile({'type':'string','not':{'const':''}},2)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        schema={'type':'string','maxLength':0,'not':{'const':''}}
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')
        self.check({'type':'string','not':{'enum':[1,None]}},['','a','é',None,1])

    def test_native_token_mask_blocks_excluded_completion(self):
        import json
        from implementation.mask_client import MaskClient
        schema={'type':'string','pattern':'^[ab]{1,2}$','not':{'enum':['a','ab']}}
        plan=self.compile(schema)['artifact']['plan']
        vocab=['"a"','"ab"','"aa"','"b"','"a','a"','EOS']
        path=self.path/'vocab.json';path.write_text(json.dumps(dict(vocabulary=vocab,eos_id=6)))
        with MaskClient(path) as client:
            result=client.command(op='compile',id='excluding',spec=dict(kind='dfa',byte_dfa=plan,max_value_bytes=4))
            self.assertEqual(result['status'],'compiled')
            for tokens in [2,3]:
                state=client.command(op='start',id=str(tokens),domain='excluding',max_tokens=tokens,max_value_bytes=4)
                self.assertNotIn(0,state['allowed'])
                self.assertNotIn(1,state['allowed'])
                self.assertIn(2,state['allowed'])
                self.assertIn(3,state['allowed'])
                self.assertEqual(4 in state['allowed'],tokens==3)
