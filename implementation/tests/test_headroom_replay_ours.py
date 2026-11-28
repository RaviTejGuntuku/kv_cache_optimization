"""CPU protocol tests: shared reasoning, aggregate tokens, no retries/cache."""
import unittest
from unittest.mock import Mock, patch

from implementation import headroom_replay_ours as replay


class Tokenizer:
    def __init__(self):
        self.templates = []

    def apply_chat_template(self, messages, **kwargs):
        self.templates.append((messages, kwargs))
        return [7]

    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids)


class Session:
    def __init__(self, outputs):
        self.tokenizer = Tokenizer()
        self.outputs = iter(outputs)
        self.calls = []
        self.budgets = []
        self.reason = Mock(side_effect=AssertionError('No per-hole reasoning'))

    def generate(self, ids, budget, *, phase, engine):
        self.budgets.append(budget)
        wire, finish = next(self.outputs)
        tokens = list(wire.encode()) + ([0] if finish == 'eos' else [])
        assert len(tokens) <= budget
        call = dict(output_ids=tokens, finish_reason=finish, phase=phase)
        self.calls.append(call)
        return call


class Runtime:
    def __init__(self, decisions):
        self.decisions = iter(decisions)
        self.sent = []

    def __enter__(self): return self
    def __exit__(self, *args): pass
    def receive(self): return next(self.decisions)
    def send(self, value): self.sent.append(value)


def packet(*args):
    return dict(breakpoint='VALUE', target='/x', task='Original request: any valid instance',
                committed={}, schema_constraints=dict(local={}), generation_limits={}, response_codec='json_value')


def prepared():
    return dict(case=dict(schema={}, id='test'), compiled=dict(status='compiled', artifact={}),
                compile_seconds=.25)


class ReplayTests(unittest.TestCase):
    def run_adapter(self, session, runtime, budget=4096):
        masks = Mock()
        mask = Mock()
        masks.make.return_value = mask, 'native_test'
        with patch.object(replay, 'RuntimeSession', return_value=runtime), \
             patch.object(replay, 'prompt_packet', side_effect=packet):
            output = replay.generate_ours(session, prepared(), masks,
                                          dict(text='Shared original reasoning'), budget)
        return output, masks, mask

    def test_one_aggregate_budget_no_1024_cap_and_reasoning_disabled(self):
        wire = '"' + 'a'*1100 + '"'
        session = Session([(wire, 'eos'), ('7', 'eos')])
        runtime = Runtime([dict(status='need_input'), dict(status='need_input', response_codec='json_number_text'),
                           dict(status='success', value=dict(x='a'*1100, y=7))])
        output, masks, mask = self.run_adapter(session, runtime)
        self.assertEqual(session.budgets, [4096, 2993])
        self.assertEqual(output['generated_tokens'], 1105)
        self.assertEqual(runtime.sent, ['a'*1100, '7'])
        self.assertEqual(mask.cancel.call_count, 2)
        self.assertEqual(masks.make.call_args_list[0].args[1], 4096)
        self.assertFalse(masks.make.call_args.kwargs['allow_semantic_failure'])
        session.reason.assert_not_called()
        for messages, options in session.tokenizer.templates:
            self.assertFalse(options['enable_thinking'])
            self.assertIn('Shared original reasoning', messages[0]['content'])
            self.assertNotIn('prefer the smallest', messages[0]['content'])
        self.assertEqual(output['result']['status'], 'success')

    def test_more_than_128_holes_succeed_with_aggregate_tokens_available(self):
        session = Session([('0', 'eos')] * 150)
        runtime = Runtime([dict(status='need_input')] * 150 +
                          [dict(status='success', value=[0] * 150)])
        output, _, mask = self.run_adapter(session, runtime)
        self.assertEqual(output['result']['status'], 'success')
        self.assertEqual(output['generated_tokens'], 300)
        self.assertEqual(len(runtime.sent), 150)
        self.assertEqual(mask.cancel.call_count, 150)
        self.assertEqual(session.budgets[-1], 4096 - 298)

    def test_exhaustion_does_not_retry_or_submit_partial_value(self):
        session = Session([('1234', 'token_limit')])
        runtime = Runtime([dict(status='need_input')])
        output, _, mask = self.run_adapter(session, runtime, budget=4)
        self.assertEqual(output['result']['code'], 'DOCUMENT_TOKEN_LIMIT_EXCEEDED')
        self.assertEqual(output['generated_tokens'], 4)
        self.assertEqual(runtime.sent, [])
        self.assertEqual(len(session.calls), 1)
        mask.cancel.assert_called_once()

    def test_exact_budget_can_finish_document_but_not_another_hole(self):
        for next_decision, expected in [(dict(status='success', value=1), 'success'),
                                        (dict(status='need_input'), 'error')]:
            session = Session([('1', 'eos')])
            runtime = Runtime([dict(status='need_input'), next_decision])
            output, _, _ = self.run_adapter(session, runtime, budget=2)
            self.assertEqual(output['result']['status'], expected)
            self.assertEqual(output['generated_tokens'], 2)
            self.assertEqual(len(session.calls), 1)

    def test_prepare_compiles_before_model_with_cache_disabled(self):
        with patch.object(replay, 'compile_schema', return_value=dict(status='error', code='UNSUPPORTED_COMBINATION')) as compile:
            result = replay.prepare_ours({}, 'original instruction', 'case1')
        self.assertFalse(compile.call_args.kwargs['use_cache'])
        self.assertEqual(compile.call_args.args[1:], (32768, replay.NUMERIC_PROFILE, dict(max_recursive_calls=128)))
        session = Session([])
        output = replay.generate_ours(session, result, Mock(), dict(text='unused'))
        self.assertEqual(output['generated_tokens'], 0)
        self.assertEqual(session.calls, [])

    def test_native_compiler_runtime_roundtrip_with_two_holes(self):
        from implementation.run_semantic_tasks import COMPILER, RUNTIME
        if not COMPILER.exists() or not RUNTIME.exists():
            self.skipTest('Native compiler/runtime not built')
        schema = dict(type='object', properties=dict(a=dict(enum=['x', 'y']), b=dict(enum=['x', 'y'])),
                      required=['a', 'b'], additionalProperties=False)
        ready = replay.prepare_ours(schema, 'Generate any valid instance.', 'native-smoke')
        self.assertEqual(ready['compiled']['status'], 'compiled')
        session = Session([('0', 'eos'), ('1', 'eos')])
        masks = Mock()
        masks.make.return_value = Mock(), 'finite'
        output = replay.generate_ours(session, ready, masks, dict(text='Choose x then y.'))
        self.assertEqual(output['result']['value'], dict(a='x', b='y'))
        self.assertTrue(output['schema_valid'])
        self.assertEqual(session.budgets, [4096, 4094])

    def test_engine_tracks_tokens_and_mutates_session_logits(self):
        inner = Mock(return_value=[Mock()])
        logits = Mock()
        engine = replay.SessionHoleEngine(inner)
        engine.accept(42)
        engine.mask(logits)
        self.assertEqual(inner.call_args.args[1], [42])
        logits.unsqueeze.assert_called_once_with(0)
        logits.copy_.assert_called_once()
        engine.close()
        inner.cancel.assert_called_once()


if __name__ == '__main__':
    unittest.main()
