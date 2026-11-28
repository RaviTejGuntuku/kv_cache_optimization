import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, MistralConfig, MistralForCausalLM

from benchmarking.grammar_headroom.attention_received import received_attention


class ReceivedAttentionTests(unittest.TestCase):
    def test_cached_decode_matches_full_prefix_for_both_model_families(self):
        for config_class, model_class in [(Qwen3Config, Qwen3ForCausalLM),
                                          (MistralConfig, MistralForCausalLM)]:
            with self.subTest(model=model_class.__name__):
                torch.manual_seed(7)
                config = config_class(vocab_size=32, hidden_size=32, intermediate_size=64,
                                      num_hidden_layers=2, num_attention_heads=4,
                                      num_key_value_heads=2, head_dim=8,
                                      max_position_embeddings=64, sliding_window=None)
                config._attn_implementation = 'eager'
                model = model_class(config).eval()
                prefix = torch.tensor([[1, 2, 3]])
                with torch.inference_mode():
                    first = model(prefix, use_cache=True, output_attentions=True)
                    initial, heads = received_attention(first.attentions)
                    self.assertEqual(tuple(initial.shape), (2, 3))
                    self.assertEqual(heads, [4, 4])  # Query heads, not two KV heads.
                    for token in [4, 5]:
                        prefix = torch.cat([prefix, torch.tensor([[token]])], dim=1)
                        cached = model(torch.tensor([[token]]), past_key_values=first.past_key_values,
                                       use_cache=True, output_attentions=True)
                        full = model(prefix, use_cache=False, output_attentions=True)
                        actual, heads = received_attention(cached.attentions)
                        reference, _ = received_attention(full.attentions)
                        self.assertEqual(tuple(actual.shape), (2, prefix.shape[1]))
                        torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)
                        torch.testing.assert_close(actual.sum(-1), torch.tensor(heads).float())
                        torch.testing.assert_close(cached.logits[:, -1], full.logits[:, -1],
                                                   atol=1e-6, rtol=1e-5)
                        first = cached

    def test_forced_chunk_query_rows_preserve_key_columns(self):
        weights = torch.tensor([[[[1., 0., 0.], [.25, .75, 0.]],
                                  [[1., 0., 0.], [.5, .5, 0.]]]])
        actual, heads = received_attention((weights,), query_index=1)
        torch.testing.assert_close(actual, torch.tensor([[.75, 1.25, 0.]]))
        self.assertEqual(heads, [2])

    def test_missing_or_bad_attention_is_not_successful_capture(self):
        for weights in [None, (), (None,), (torch.zeros(1, 2, 1, 3),),
                        (torch.ones(2, 2, 1, 1),)]:
            with self.subTest(weights=weights):
                with self.assertRaises(ValueError):
                    received_attention(weights)


if __name__ == '__main__':
    unittest.main()
