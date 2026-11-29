import time
import unittest
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from .structured_generation_lmql import prepare
from .structured_generation_session import Session, SchemaRejected, StopRequest


class LMQLTests(unittest.TestCase):
    def test_rejects_semantic_loss(self):
        session = SimpleNamespace(config=dict(do_sample=False))
        with self.assertRaises(SchemaRejected):
            prepare({'type':'array','items':{'type':'integer'},'uniqueItems':True}, None, None, session)

    def test_native_model_transport_and_accounting(self):
        # Tiny random weights exercise the real Transformers/LMQL transport;
        # these are interface checks, never measured study outputs.
        tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',
            revision='b968826d9c46dd6066d109eabc6255188de91218', local_files_only=True)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=151936, hidden_size=32,
            intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, max_position_embeddings=2048,
            eos_token_id=151645)).eval()
        model.generation_config.eos_token_id = [151645,151643]
        session = Session(model, tokenizer, 'Qwen/Qwen3-8B', time.monotonic()+60)
        adapter = prepare({'enum':['red','blue']}, tokenizer, model, session)
        # Test transport separately from the JSON Schema-to-regex frontend.
        adapter.pattern = '(red|blue)'
        output, work = adapter.generate(session,
            dict(final_ids=tokenizer.encode('Complete: ', add_special_tokens=False)), 64)
        self.assertIn(output, ['red','blue'])
        self.assertGreater(len(session.calls), 0)
        self.assertEqual(work['lmql_model_generated'], sum(len(c['output_ids']) for c in session.calls))
        self.assertEqual(session.counters['model_forward_calls'], work['lmql_model_generated'])
        self.assertLessEqual(work['lmql_model_generated'],64)
        self.assertTrue(all(0<len(c['output_ids'])<=16 for c in session.calls))
        # A deadline can be wrapped by the native transport rather than arrive
        # as the original exception. It remains an incomplete request.
        def wrapped_deadline(**kwargs):
            raise RuntimeError("failed to generate tokens 'request_deadline'")
        adapter.query=wrapped_deadline
        session.deadline=time.monotonic()-1
        with self.assertRaises(StopRequest) as timeout:
            adapter.generate(session,dict(final_ids=tokenizer.encode('Complete: ',add_special_tokens=False)),16)
        self.assertEqual(timeout.exception.status,'incomplete')
        self.assertEqual(str(timeout.exception),'request_deadline')


if __name__ == '__main__':
    unittest.main()
