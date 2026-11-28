import unittest
from types import SimpleNamespace
import torch
from implementation.live_comparison import Decoder,baseline_prompt

class FakeTokenizer:
    eos_token_id=0
    def apply_chat_template(self,messages,**kw):return messages[0]['content']
    def encode(self,text,**kw):return [2,2]
    def decode(self,ids,**kw):return ''.join(str(i) for i in ids)

class FakeModel:
    device='cpu'
    def __call__(self,input_ids,past_key_values,use_cache):
        turn=past_key_values or 0
        logits=torch.tensor([[[0.,3.,1.]]] if turn==0 else [[[4.,0.,0.]]])
        return SimpleNamespace(logits=logits,past_key_values=turn+1)

class ComparisonTests(unittest.TestCase):
    def test_masks_applied_before_selection_and_eos_counted(self):
        decoder=Decoder(FakeModel(),FakeTokenizer());seen=[]
        def mask(scores,tokens):
            seen.append(list(tokens))
            if not tokens:scores[0,1]=-float('inf')
            return scores
        result=decoder.generate('request',3,mask)
        self.assertEqual(result['wire'],'2');self.assertEqual(seen,[[],[2]])
        self.assertEqual(result['metadata']['output_tokens'],2)
        with self.assertRaisesRegex(RuntimeError,'TOKEN_LIMIT_EXCEEDED'):decoder.generate('request',1)

    def test_no_context_truncation_or_reference_leak(self):
        with self.assertRaisesRegex(ValueError,'CONTEXT_LIMIT_EXCEEDED'):
            Decoder(FakeModel(),FakeTokenizer(),2).generate('request',1)
        task=dict(input={'prompt_or_description':'extract x'},schema={'type':'string'},reference='SECRET')
        self.assertNotIn('SECRET',baseline_prompt(task));self.assertIn('extract x',baseline_prompt(task))

    def test_reasoning_is_excluded_from_mask_and_final_answer(self):
        class ReasonTokenizer(FakeTokenizer):
            def convert_tokens_to_ids(self,token):return 3
        class ReasonModel:
            device='cpu'
            def __call__(self,input_ids,past_key_values,use_cache):
                step=past_key_values or 0
                logits=torch.full((1,1,5),-10.)
                logits[0,0,[4,1,3,2,0][step]]=10.
                return SimpleNamespace(logits=logits,past_key_values=step+1)
        class Mask:
            def __init__(self):self.budget=None;self.prefixes=[]
            def initialize(self,tokens):
                if self.budget is None:self.budget=tokens
            def __call__(self,scores,generated):self.prefixes.append(list(generated));return scores
        mask=Mask();result=Decoder(ReasonModel(),ReasonTokenizer()).generate('request',8,mask,reasoning=True)
        self.assertEqual(result['wire'],'2')
        self.assertEqual(result['metadata']['reasoning_tokens'],3)
        self.assertEqual(mask.budget,5)
        self.assertEqual(mask.prefixes,[[],[2]])

    def test_reasoning_separator_does_not_select_failure_language(self):
        class Tokenizer(FakeTokenizer):
            def convert_tokens_to_ids(self,token):return 3
            def decode(self,ids,**kw):return '\n\n' if ids==[4] else super().decode(ids,**kw)
        class Model:
            device='cpu'
            def __call__(self,input_ids,past_key_values,use_cache):
                step=past_key_values or 0;logits=torch.full((1,1,5),-10.)
                logits[0,0,[1,3,4,2,0][step]]=10.
                return SimpleNamespace(logits=logits,past_key_values=step+1)
        class Mask:
            def __init__(self):self.budget=None;self.prefixes=[]
            def initialize(self,tokens):
                if self.budget is None:self.budget=tokens
            def __call__(self,scores,generated):self.prefixes.append(list(generated));return scores
        mask=Mask();result=Decoder(Model(),Tokenizer()).generate('request',6,mask,reasoning=True)
        self.assertEqual(result['wire'],'2')
        self.assertEqual(mask.budget,3)
        self.assertEqual(mask.prefixes,[[],[2]])
        self.assertEqual(result['metadata']['reasoning_tokens'],2)
        self.assertEqual(result['metadata']['framing_tokens'],1)
        self.assertEqual(result['metadata']['output_tokens'],5)

    def test_plain_baseline_has_no_masks(self):
        from unittest.mock import patch
        from implementation.live_comparison import make_baseline_mask
        with patch('implementation.live_comparison.BaselineMask') as constructor:
            self.assertIsNone(make_baseline_mask('plain',{'type':'object'},None,10))
            constructor.assert_not_called()
            make_baseline_mask('xgrammar',{},None,10)
            constructor.assert_called_once()

    def test_bounded_unicode_hole_uses_native_mask(self):
        import json
        import tempfile
        from pathlib import Path
        from implementation.live_comparison import HoleMasks
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'vocabulary.json'
            path.write_text(json.dumps(dict(vocabulary=[[],list('"é"'.encode()),list(b'"ab"')],eos_id=0)))
            holes=HoleMasks(path,FakeTokenizer(),3)
            try:
                decision=dict(kind='VALUE',schema_constraints=dict(type='string',minLength=1,maxLength=1),max_value_bytes=4)
                mask,kind=holes.make_value(decision,2)
                self.assertEqual(kind,'native_string')
                scores=mask(torch.tensor([[5.,1.,9.]]),[])
                self.assertEqual(scores.argmax().item(),1)
                scores=mask(torch.tensor([[5.,1.,9.]]),[1])
                self.assertEqual(scores.argmax().item(),0)
                mask.cancel()
            finally: holes.close()
