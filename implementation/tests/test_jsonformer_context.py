"""Configurable context reaches the JSONformer wrapper without model downloads."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
import transformers  # Import before sys.modules patch; retain torch operator registrations.
from implementation.jsonformer_baseline import BudgetedModel, generate


class Model:
    device = 'cpu'
    config = SimpleNamespace(vocab_size=2)

    def forward(self, inputs, **kwargs):
        return SimpleNamespace(logits=torch.zeros((1, 1, 2)))

    def generate(self, inputs, **kwargs):
        self.last_max_new_tokens = kwargs['max_new_tokens']
        return torch.cat([inputs, torch.zeros((1, self.last_max_new_tokens), dtype=torch.long)], dim=-1)


class Tokenizer:
    def decode(self, ids, **kwargs):
        return 'test input'


class LongPromptJsonformer:
    def __init__(self, model, tokenizer, schema, prompt, **configuration):
        self.model = model
        self.number_logit_processor = SimpleNamespace(allowed_mask=torch.tensor([True, False]))

    def __call__(self):
        self.model.forward(torch.zeros((1, 16384), dtype=torch.long))
        return True


class JsonformerContextTests(unittest.TestCase):
    def call_adapter(self, **kwargs):
        # Substitute only the upstream class; exercise the real adapter/wrapper.
        with patch.dict(sys.modules, {'jsonformer': SimpleNamespace(Jsonformer=LongPromptJsonformer)}):
            return generate(Model(), Tokenizer(), {'type': 'boolean'}, 'request', 4, **kwargs)

    def test_default_still_rejects_16384_token_prompt(self):
        with self.assertRaisesRegex(ValueError, 'CONTEXT_LIMIT_EXCEEDED') as caught:
            self.call_adapter()
        self.assertEqual(caught.exception.metadata['max_context'], 16384)

    def test_explicit_larger_context_reaches_upstream_wrapper(self):
        value, metadata = self.call_adapter(max_context=32768)
        self.assertIs(value, True)
        self.assertEqual(metadata['max_context'], 32768)
        self.assertEqual(metadata['output_tokens'], 1)

    def test_explicit_smaller_context_is_enforced(self):
        with self.assertRaisesRegex(ValueError, 'CONTEXT_LIMIT_EXCEEDED') as caught:
            self.call_adapter(max_context=8192)
        self.assertEqual(caught.exception.metadata['max_context'], 8192)

    def test_generation_reserves_only_remaining_context(self):
        model = Model()
        wrapped = BudgetedModel(model, Tokenizer(), 20, max_context=8)
        result = wrapped.generate(torch.zeros((1, 6), dtype=torch.long), max_new_tokens=10)
        self.assertEqual(model.last_max_new_tokens, 2)
        self.assertEqual(result.shape[-1], 8)
        self.assertEqual(wrapped.remaining, 18)


if __name__ == '__main__':
    unittest.main()
