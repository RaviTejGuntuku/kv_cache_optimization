import unittest
from types import SimpleNamespace
import torch
from implementation.jsonformer_baseline import BudgetedModel,JsonformerBudgetExceeded,generate,align_number_mask


class Tokenizer:
    def decode(self,ids,**kw):return str(ids.tolist())


class Model:
    device='cpu'
    config=SimpleNamespace(vocab_size=4)
    def generate(self,inputs,**kw):
        self.kw=kw
        return torch.cat([inputs,torch.ones((1,kw['max_new_tokens']),dtype=torch.long)],dim=-1)
    def forward(self,inputs,**kw):return SimpleNamespace(logits=torch.zeros((1,1,4)))


class JsonformerTests(unittest.TestCase):
    def test_global_budget_includes_direct_decisions(self):
        model=Model();wrapped=BudgetedModel(model,Tokenizer(),3)
        inputs=torch.tensor([[1,2]])
        wrapped.forward(inputs)
        result=wrapped.generate(inputs,max_new_tokens=10,temperature=1)
        self.assertEqual(result.shape[-1],4)
        self.assertFalse(model.kw['do_sample'])
        self.assertEqual(wrapped.remaining,0)
        with self.assertRaises(JsonformerBudgetExceeded):wrapped.forward(inputs)
        with self.assertRaises(JsonformerBudgetExceeded):wrapped.generate(inputs,max_new_tokens=1)

    def test_padding_preserves_original_numeric_token_choices(self):
        processor=SimpleNamespace(allowed_mask=torch.tensor([True,False,True]))
        align_number_mask(processor,5,'cpu')
        self.assertEqual(processor.allowed_mask.tolist(),[True,False,True,False,False])
        with self.assertRaises(ValueError):align_number_mask(processor,2,'cpu')

    def test_context_is_not_silently_truncated(self):
        wrapped=BudgetedModel(Model(),Tokenizer(),3,max_context=2)
        with self.assertRaisesRegex(ValueError,'CONTEXT_LIMIT_EXCEEDED'):wrapped.forward(torch.tensor([[1,2]]))

    def test_upstream_called_with_unchanged_schema_and_retry_accounting(self):
        from unittest.mock import patch
        import transformers
        if not hasattr(transformers,'LogitsWarper'):transformers.LogitsWarper=transformers.LogitsProcessor
        schema={'type':'object','properties':{'x':{'type':'string','enum':['only']}}}
        class FakeJsonformer:
            def __init__(self,model,tokenizer,json_schema,prompt,**configuration):
                self.assert_schema=json_schema;self.prompt=prompt
                self.number_logit_processor=SimpleNamespace(allowed_mask=torch.tensor([True,False]))
            def __call__(self):
                self.generate_number(iterations=1)
                return {'x':'invalid'}
            def generate_number(self,temperature=None,iterations=0):return 1
        with patch('jsonformer.Jsonformer',FakeJsonformer):
            value,metadata=generate(Model(),Tokenizer(),schema,'original request',5)
        self.assertEqual(value,{'x':'invalid'}) # No repair or added enforcement.
        self.assertEqual(metadata['internal_numeric_retries'],[1])


if __name__=='__main__':unittest.main()
