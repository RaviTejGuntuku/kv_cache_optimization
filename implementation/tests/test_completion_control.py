import random
import unittest
import torch

from implementation.completion_control import CompletionControl, select_refusing, terminates
from implementation.mask_modes import MaskEngine
from implementation.tests.test_mask_modes import fixed_mask


class CompletionControlTests(unittest.TestCase):
    def test_refusal_detects_content_plus_closure_and_escaped_quote(self):
        vocabulary = [b'a"', b'\\"', b'EOS']
        picked = select_refusing([0,1,2], b'"', vocabulary, 2, {'kind':'VALUE'}, random.Random(0))
        self.assertEqual(picked, dict(token=1, actor='selector', nonterminating_count=1))
        picked = select_refusing([0,2], b'"', vocabulary, 2, {'kind':'VALUE'}, random.Random(0))
        self.assertEqual(picked['actor'],'runtime')
        self.assertFalse(terminates(b'1',0,b'0',2,{'kind':'CHOICE'}))
        self.assertTrue(terminates(b'10',2,b'',2,{'kind':'CHOICE'}))

    def test_singleton_forcing_does_not_depend_on_model_logit(self):
        engine = MaskEngine(fixed_mask([2]), 'native', mode=2, temperature=1, measure=False)
        control = CompletionControl([b'0',b'1',b''],2,{'kind':'CHOICE'})
        engine.completion_control = control
        scores = torch.tensor([10.,1.,-float('inf')])
        engine.mask(scores)
        self.assertEqual(int(scores.argmax()),2)
        self.assertEqual(scores[2],0)
        engine.accept(2)
        self.assertEqual(engine.metrics['completion_control']['forced_termination_tokens'],1)

    def test_preserves_semantic_choice_among_closing_tokens(self):
        control = CompletionControl([b'a"',b'b"',b''],2,{'kind':'VALUE'})
        control.wire=b'"'
        scores=torch.tensor([2.,7.,-float('inf')])
        before=scores.clone()
        control.apply(scores,torch.tensor([True,True,False]))
        self.assertTrue(torch.equal(scores,before))
        self.assertEqual(control.metrics['forced_tokens'],0)

    def test_no_token_can_be_injected_into_empty_mask(self):
        control = CompletionControl([b''],0,{'kind':'VALUE'})
        with self.assertRaisesRegex(RuntimeError,'empty admitted mask'):
            control.apply(torch.zeros(1),torch.zeros(1,dtype=torch.bool))

    def test_rejects_ignoring_forced_token(self):
        control = CompletionControl([b'0',b''],1,{'kind':'CHOICE'})
        control.apply(torch.zeros(2),torch.tensor([False,True]))
        with self.assertRaisesRegex(RuntimeError,'FORCED_TOKEN_IGNORED'):
            control.accept(0)

    def test_production_sequential_path_forces_closure_and_eos(self):
        from implementation.tests.test_strict_integration import StrictIntegration
        result, session = StrictIntegration().run_schema(
            {'type':'string','pattern':'^a*b$','maxLength':4}, measure=False)
        self.assertEqual(result['result']['value'],'aaab')
        self.assertTrue(result['schema_valid'])
        events=result['trace'][0]['mask_metrics']['completion_control']['events']
        self.assertTrue(any(e['token']==ord('"') and e['termination'] for e in events))
        self.assertTrue(any(e['token']==256 and e['termination'] for e in events))
        self.assertEqual(session.calls[0]['finish_reason'],'eos')
