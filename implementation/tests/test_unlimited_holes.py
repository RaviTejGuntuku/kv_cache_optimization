"""No model required: unlimited aggregate tokens, actual context per hole."""
import unittest
from unittest.mock import Mock, patch

from implementation import headroom_replay_ours as replay
from implementation.tests.test_headroom_replay_ours import Runtime, Tokenizer, packet, prepared


class UnlimitedSession:
    def __init__(self, outputs, context=8192):
        self.context = context
        self.tokenizer = Tokenizer()
        self.outputs = iter(outputs)
        self.calls = []
        self.budgets = []
        self.reason = Mock(side_effect=AssertionError('No per-hole reasoning'))

    def generate(self, ids, budget, *, phase, engine):
        self.budgets.append(budget)
        assert budget is None
        wire, finish = next(self.outputs)
        tokens = list(wire.encode()) + ([0] if finish == 'eos' else [])
        assert len(tokens) <= self.context - len(ids)
        call = dict(output_ids=tokens, finish_reason=finish, phase=phase)
        self.calls.append(call)
        return call


class UnlimitedHoleTests(unittest.TestCase):
    def run_adapter(self, session, runtime):
        masks = Mock()
        masks.make.return_value = Mock(), 'native_test'
        with patch.object(replay, 'RuntimeSession', return_value=runtime), \
             patch.object(replay, 'prompt_packet', side_effect=packet):
            result = replay.generate_ours(session, prepared(), masks, {'text': 'Shared reasoning'},
                                          final_budget=None, prompt_interface='concise-v1')
        return result, masks

    def test_more_than_4096_total_tokens_without_reducing_later_holes(self):
        wire = '"' + 'a' * 2500 + '"'
        session = UnlimitedSession([(wire, 'eos'), (wire, 'eos')], context=4096)
        runtime = Runtime([{'status': 'need_input'}, {'status': 'need_input'},
                           {'status': 'success', 'value': ['a' * 2500, 'a' * 2500]}])
        result, masks = self.run_adapter(session, runtime)
        self.assertEqual(result['generated_tokens'], 5006)  # Includes both EOS.
        self.assertEqual(session.budgets, [None, None])
        self.assertEqual([c.args[1] for c in masks.make.call_args_list], [4095, 4095])
        self.assertEqual(result['result']['status'], 'success')
        self.assertIsNone(result['final_token_budget'])
        self.assertIsNone(result['per_hole_token_cap'])
        self.assertEqual(len(runtime.sent), 2)
        session.reason.assert_not_called()

    def test_more_than_4096_holes_no_hole_count_cutoff(self):
        count = 4100
        session = UnlimitedSession([('0', 'eos')] * count, context=32)
        runtime = Runtime([{'status': 'need_input'}] * count + [{'status': 'success', 'value': 0}])
        result, masks = self.run_adapter(session, runtime)
        self.assertEqual(result['generated_tokens'], count * 2)
        self.assertEqual(len(runtime.sent), count)
        self.assertEqual(masks.make.call_count, count)

    def test_mask_uses_actual_tokenized_prompt_space_including_eos(self):
        session = UnlimitedSession([('0', 'eos')], context=5)
        session.tokenizer.apply_chat_template = Mock(return_value=[7, 8, 9])
        runtime = Runtime([{'status': 'need_input'}, {'status': 'success', 'value': 0}])
        result, masks = self.run_adapter(session, runtime)
        self.assertEqual(masks.make.call_args.args[1], 2)
        self.assertEqual(result['generated_tokens'], 2)
        stats = session.calls[0]['hole']['prompt_stats']
        self.assertEqual(stats['available_context_tokens'], 2)
        self.assertEqual(stats['mask_capacity_basis'], 'actual_remaining_model_context')

    def test_full_or_oversized_context_does_not_start_mask_or_model(self):
        for context in (0, 1):
            session = UnlimitedSession([], context=context)
            runtime = Runtime([{'status': 'need_input'}])
            result, masks = self.run_adapter(session, runtime)
            self.assertEqual(result['result']['code'], 'CONTEXT_LIMIT_EXCEEDED')
            self.assertEqual(result['generated_tokens'], 0)
            self.assertEqual(runtime.sent, [])
            self.assertEqual(session.calls, [])
            masks.make.assert_not_called()
            self.assertFalse(result['trace'][0]['model_call_started'])

    def test_context_finish_is_not_document_token_budget_failure(self):
        session = UnlimitedSession([('12', 'context_limit')], context=3)
        runtime = Runtime([{'status': 'need_input'}])
        result, _ = self.run_adapter(session, runtime)
        self.assertEqual(result['result']['code'], 'CONTEXT_LIMIT_EXCEEDED')
        self.assertEqual(result['generated_tokens'], 2)
        self.assertEqual(runtime.sent, [])

    def test_session_partial_failure_is_preserved_with_prompt_metadata(self):
        session = UnlimitedSession([], context=8)
        def fail(*args, **kwargs):
            session.calls.append(dict(output_ids=[49, 50, 51], finish_reason=None))
            raise RuntimeError('job walltime checkpoint')
        session.generate = Mock(side_effect=fail)
        runtime = Runtime([{'status': 'need_input'}])
        with self.assertRaisesRegex(RuntimeError, 'job walltime checkpoint'):
            self.run_adapter(session, runtime)
        self.assertEqual(session.calls[0]['output_ids'], [49, 50, 51])
        self.assertEqual(session.calls[0]['hole']['index'], 0)
        self.assertEqual(runtime.sent, [])
        session.generate.assert_called_once()


if __name__ == '__main__':
    unittest.main()
