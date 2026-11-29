import random
import unittest
from implementation.adversarial_feedback import terminates

class TerminationDetection(unittest.TestCase):
    def test_string_closure_and_escaped_quotes(self):
        d = dict(kind='VALUE')
        self.assertTrue(terminates(b'"ab', 0, b'c"', 9, d))
        self.assertFalse(terminates(b'"ab', 0, b'\\"', 9, d))
        self.assertFalse(terminates(b'"', 0, b'\xc3', 9, d))
        self.assertTrue(terminates(b'"\xc3', 0, b'\xa9"', 9, d))

    def test_indices_and_numbers_need_eos(self):
        for kind in ('CHOICE','COUNT','PRESENCE','VALUE'):
            self.assertFalse(terminates(b'1', 0, b'0', 9, dict(kind=kind)))
            self.assertTrue(terminates(b'10', 9, b'', 9, dict(kind=kind)))

    def test_structured_closure(self):
        self.assertTrue(terminates(b'["a"',0,b']',9,dict(kind='VALUE')))
        self.assertFalse(terminates(b'["a"',0,b',',9,dict(kind='VALUE')))

class NativeCompletion(unittest.TestCase):
    def test_budget_forces_string_closure_and_eos(self):
        import json
        import tempfile
        from pathlib import Path
        from implementation.mask_client import MaskClient
        from implementation.adversarial_feedback import fill_hole
        class Masks:
            def token_allowance(self, decision): return 6
            def make_value(self, decision, budget):
                return ('s', self.client.command(op='start', id='s', domain='d', max_tokens=budget)), 'native_string'
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'vocab.json'
            vocabulary=[b'"',b'a',b'aa',b'EOS']
            path.write_text(json.dumps(dict(vocabulary=[x.decode() for x in vocabulary],eos_id=3)))
            with MaskClient(path) as client:
                self.assertEqual(client.command(op='compile',id='d',spec=dict(kind='string',max_value_bytes=30))['status'],'compiled')
                masks=Masks();masks.client=client
                result=fill_hole(masks,dict(kind='VALUE',path='',schema_constraints={'type':'string'}),vocabulary,3,random.Random(0))
                self.assertEqual(len(result['steps']),6)
                self.assertEqual([s['actor'] for s in result['steps'][-2:]],['runtime','runtime'])
                self.assertEqual(result['local_errors'],[])
                self.assertIsInstance(json.loads(result['wire']),str)
