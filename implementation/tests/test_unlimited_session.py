"""CPU-only tests of frozen-session adaptation, accounting and boundaries."""
import time
import unittest
from types import SimpleNamespace

import torch

from benchmarking.grammar_headroom.national_compute import session as frozen
from implementation.unlimited_session import unlimited_session_class


class Tokenizer:
    def decode(self, ids, **kwargs):
        return ','.join(map(str, ids))

    def apply_chat_template(self, messages, **kwargs):
        return [7]

    def convert_tokens_to_ids(self, text):
        return 151668


class Model:
    device = SimpleNamespace(type='cpu')
    config = SimpleNamespace(max_position_embeddings=10000)
    generation_config = SimpleNamespace(to_dict=lambda: {'do_sample': False, 'eos_token_id': 0})


class UnlimitedSessionTests(unittest.TestCase):
    def make(self, tokens, *, context=10000, callback=None, model_id='test', instrument=True):
        # Replace model forwards only; keep actual frozen check/reason/sample.
        cls = unlimited_session_class(frozen)
        class Scripted(cls):
            def prefix(self, ids):
                self.check(len(ids))
                self.ids = list(ids)
                self.next_logits()

            def next_logits(self):
                token = next(self.script)
                self.logits = torch.full((max(2, token + 1),), -torch.inf)
                self.logits[token] = 0

            def forward(self, ids, kind='decode'):
                self.check(len(self.ids) + len(ids))
                self.ids.extend(ids)
                self.next_logits()

        session = Scripted(Model(), Tokenizer(), model_id, time.monotonic() + 60,
                           progress=lambda *a, **kw: None, instrument=instrument,
                           checkpoint=callback)
        session.context = context
        session.script = iter(tokens)
        return session

    def test_more_than_4096_tokens_then_eos_and_detached_checkpoints(self):
        checkpoints = []
        s = self.make([1] * 5000 + [0], callback=checkpoints.append)
        accepted = []
        engine = SimpleNamespace(mask=lambda logits: None, accept=accepted.append)
        call = s.generate([7], None, phase='final', engine=engine)
        self.assertEqual(call['finish_reason'], 'eos')
        self.assertEqual(len(call['output_ids']), 5001)
        self.assertEqual(accepted, call['output_ids'])
        self.assertEqual([len(c['output_ids']) for c in checkpoints[:-1]], list(range(128, 5001, 128)))
        self.assertEqual(checkpoints[-1]['checkpoint_kind'], 'end')
        self.assertEqual(len(checkpoints[0]['output_ids']), 128)
        self.assertEqual(call['text'], s.tokenizer.decode(call['output_ids']))
        for key in ['seconds', 'prefill_wall_seconds', 'decode_wall_seconds', 'time_to_first_token_seconds']:
            self.assertGreaterEqual(call[key], 0)

    def test_context_failure_keeps_partial_tokens_text_and_timing(self):
        checkpoints = []
        s = self.make([1] * 10, context=4, callback=checkpoints.append)
        with self.assertRaises(frozen.StopRequest) as error:
            s.generate([7], None, phase='final')
        self.assertEqual(error.exception.status, 'context_limit')
        call = s.calls[-1]
        self.assertEqual(call['output_ids'], [1, 1, 1])
        self.assertEqual(call['text'], '1,1,1')
        self.assertEqual(call['finish_reason'], 'context_limit')
        self.assertIn('seconds', call)
        self.assertEqual(checkpoints[-1]['output_ids'], [1, 1, 1])

    def test_prefill_context_and_deadline_failure_are_recorded(self):
        for context, expired in [(1, False), (100, True)]:
            checkpoints = []
            s = self.make([0], context=context, callback=checkpoints.append)
            if expired:
                s.deadline = time.monotonic() - 1
            with self.assertRaises(frozen.StopRequest):
                s.generate([7, 8], None, phase='final')
            self.assertEqual(s.calls[-1]['output_ids'], [])
            self.assertEqual(s.calls[-1]['text'], '')
            self.assertEqual(checkpoints[-1]['checkpoint_kind'], 'end')
            self.assertEqual(s.calls[-1]['error'], 'request_deadline' if expired else '2 tokens exceed context 1')

    def test_inherited_reasoning_stops_at_native_boundary(self):
        # Qwen config samples, but one finite logit makes the choice exact.
        s = self.make([1, 151668], model_id='Qwen/test')
        result = s.reason('task', None)
        self.assertEqual(result['text'], '1')
        self.assertEqual(result['output_ids'], [1, 151668])
        self.assertEqual(result['boundary_offset'], 2)
        self.assertEqual(s.calls[-1]['finish_reason'], 'reasoning_boundary')
        s = self.make([1, 0])
        self.assertEqual(s.reason('task', None)['text'], '1')

    def test_bounded_calls_still_use_original_limit(self):
        checkpoints = []
        s = self.make([1] * 10, callback=checkpoints.append)
        self.assertEqual(s.generate([7], 3, phase='final')['finish_reason'], 'token_limit')
        self.assertEqual(s.calls[-1]['output_ids'], [1, 1, 1])
        self.assertEqual(checkpoints, [])

    def test_mask_failure_keeps_sampled_token_without_retry(self):
        checkpoints = []
        s = self.make([1, 0], callback=checkpoints.append)
        def reject(token):
            raise ValueError('accept failed')
        with self.assertRaisesRegex(ValueError, 'accept failed'):
            s.generate([7], None, phase='final', engine=SimpleNamespace(mask=lambda x: None, accept=reject))
        self.assertEqual(len(s.calls), 1)
        self.assertEqual(s.calls[0]['output_ids'], [1])
        self.assertEqual(s.calls[0]['text'], '1')
        self.assertEqual(checkpoints[-1]['finish_reason'], 'runtime_failure')
