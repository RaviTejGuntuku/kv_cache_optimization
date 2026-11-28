import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .structured_generation_session import Session, StopRequest, sample, sampling_config


class FakeTokenizer:
    def apply_chat_template(self, *args, **kwargs):
        return [10]

    def convert_tokens_to_ids(self, text):
        return 151668

    def decode(self, ids, **kwargs):
        return str(ids)


class BoundaryTests(unittest.TestCase):
    def session(self, outputs):
        publisher = SimpleNamespace(to_dict=lambda:dict(eos_token_id=[151645,151643]))
        model = SimpleNamespace(device=torch.device('cpu'), generation_config=publisher,
                                config=SimpleNamespace(max_position_embeddings=32768))
        session = Session(model, FakeTokenizer(), 'Qwen/Qwen3-8B', time.monotonic()+10)
        def generate(ids, budget, **kwargs):
            self.assertIsNone(kwargs.get('engine'))
            self.assertEqual(kwargs['boundary'], 151668)
            out = outputs[:budget]
            finish = 'reasoning_boundary' if out[-1]==151668 else 'eos' if out[-1] in session.eos else 'token_limit'
            return dict(output_ids=out, finish_reason=finish)
        session.generate = generate
        return session

    def test_native_boundary_is_preserved_in_final_prefix(self):
        state = self.session([123,151668]).reason('task', 20)
        self.assertEqual(state['final_ids'], [10,123,151668])
        self.assertEqual(state['boundary_offset'], 2)

    def test_eos_before_reasoning_boundary_blocks_final(self):
        for outputs in [[123,151645], [123,151643], [123,124]]:
            with self.assertRaises(StopRequest) as context:
                self.session(outputs).reason('task', 2)
            self.assertEqual(context.exception.status, 'reasoning_incomplete')

    def test_model_specific_sampling(self):
        base = SimpleNamespace(to_dict=lambda:dict(eos_token_id=2, top_k=50, top_p=1.))
        self.assertFalse(sampling_config('mistralai/Mistral-7B-Instruct-v0.3', base)['do_sample'])
        self.assertEqual(sampling_config('Qwen/Qwen3-8B', base)['temperature'], .6)
        self.assertEqual(sample(torch.tensor([0.,5.,1.]), {'do_sample':False}), 1)

    def test_nucleus_filter_retains_high_probability_tokens(self):
        logits = torch.log(torch.tensor([.01, .04, .45, .50]))
        config = dict(do_sample=True, temperature=1., top_k=0, top_p=.9)
        with patch('torch.multinomial', return_value=torch.tensor([3])) as draw:
            self.assertEqual(sample(logits, config), 3)
        probabilities = draw.call_args.args[0]
        self.assertEqual(probabilities[:2].tolist(), [0., 0.])
        self.assertGreater(float(probabilities[2]), 0.)
        self.assertGreater(float(probabilities[3]), 0.)


if __name__ == '__main__':
    unittest.main()
