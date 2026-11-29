"""Sequential conversation, native-domain rejection and failure accounting."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from implementation import sequential_holes as adapter
from implementation.headroom_replay_ours import prepare_ours
from implementation.tests.test_headroom_replay_ours import Runtime


class Tokenizer:
    def __init__(self):
        self.templates = []

    def apply_chat_template(self, messages, **kwargs):
        self.templates.append((deepcopy(messages), kwargs))
        text = ''.join(m['role'] + ':' + m['content'] + '\n' for m in messages) + 'assistant:'
        return list(text.encode()) if kwargs.get('tokenize', True) else text

    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()


class Session:
    def __init__(self, outputs, context=100000):
        self.context, self.ids = context, []
        self.tokenizer = Tokenizer()
        self.config = {'temperature': .6}
        self.calls, self.budgets = [], []
        self.counters = {'prefill_input_tokens': 0}
        self.outputs = iter(outputs)
        self.reason = Mock(side_effect=AssertionError('No initial reasoning'))

    def generate(self, ids, budget, *, phase, engine):
        self.budgets.append(budget)
        self.counters['prefill_input_tokens'] += len(ids) - adapter.common_prefix_length(ids, self.ids)
        wire, finish = next(self.outputs)
        tokens = list(wire.encode()) + ([0] if finish == 'eos' else [])
        self.ids = list(ids) + list(wire.encode())
        call = dict(output_ids=tokens, input_ids=list(ids), finish_reason=finish, phase=phase)
        self.calls.append(call)
        return call


def prepared():
    return dict(case=dict(schema={}, id='test', task='TASK EVIDENCE', source='SOURCE'),
                compiled=dict(status='compiled', artifact={}), compile_seconds=.25)


def packet(case, decision, index):
    return dict(breakpoint='VALUE', target='/x'+str(index), task=case['task'], source=case['source'],
                committed={}, schema_constraints=dict(local={'type': 'string'}),
                generation_limits={}, response_codec='json_value')


class SequentialTests(unittest.TestCase):
    def setup_engine(self):
        return SimpleNamespace(kind='test', metrics={'sum_removed_mass': 0}, close=Mock())

    def run_fake(self, outputs, decisions, *, budget=4096, mode=2, context=100000):
        session = Session(outputs, context)
        runtime = Runtime(decisions)
        engine = self.setup_engine()
        with patch.object(adapter, 'RuntimeSession', return_value=runtime), \
             patch.object(adapter, 'prompt_packet', side_effect=packet), \
             patch.object(adapter, 'make_engine', return_value=engine) as maker:
            result = adapter.generate_sequential(session, prepared(), Mock(), budget, mask_mode=mode)
        return result, session, runtime, engine, maker

    def test_history_is_one_conversation_and_context_occurs_once(self):
        result, session, runtime, engine, maker = self.run_fake(
            [('"Ada"', 'eos'), ('"Boston"', 'eos')],
            [{'status': 'need_input'}, {'status': 'need_input'},
             {'status': 'success', 'value': ['Ada', 'Boston']}])
        first, second = [x[0] for x in session.tokenizer.templates]
        self.assertEqual([m['role'] for m in second], ['user', 'assistant', 'user'])
        self.assertEqual(second[0], first[0])
        self.assertTrue(second[1]['content'].startswith('"Ada"'))
        self.assertEqual(result['messages'][1]['content'], '"Ada"')
        self.assertNotIn('__SEQUENTIAL_HOLE_BOUNDARY_', str(result['messages']))
        self.assertNotIn('TASK EVIDENCE', second[2]['content'])
        self.assertEqual(sum(m['content'].count('TASK EVIDENCE') for m in second), 1)
        self.assertEqual(runtime.sent, ['Ada', 'Boston'])
        self.assertGreater(result['trace'][1]['prompt_stats']['cached_prefix_tokens'], 0)
        self.assertEqual(session.calls[0]['conversation_messages'], first)
        session.reason.assert_not_called()
        self.assertEqual(result['generated_tokens'], 15)
        self.assertEqual(engine.close.call_count, 2)

    def test_qwen_like_template_preserves_sampled_prefix_despite_history_rewrite(self):
        class QwenLike(Tokenizer):
            def apply_chat_template(self, messages, **kwargs):
                text = ''.join('<start>' + m['role'] + '\n' + m['content'] + '<end>\n'
                               for m in messages)
                if kwargs.get('add_generation_prompt'):
                    text += '<start>assistant\n<think>\n\n</think>\n\n'
                return self.encode(text) if kwargs.get('tokenize', True) else text
        tokenizer = QwenLike()
        messages = [{'role':'user','content':'Context and first question'}]
        first = adapter.append_prompt_ids(tokenizer, messages)
        cached = first + tokenizer.encode('"Ada"')
        messages += [{'role':'assistant','content':'"Ada"'}, {'role':'user','content':'Next question'}]
        original_messages = deepcopy(messages)
        rerendered = tokenizer.apply_chat_template(messages, tokenize=True, **adapter.CHAT_TEMPLATE_OPTIONS)
        self.assertLess(adapter.common_prefix_length(cached, rerendered), len(cached))
        appended = adapter.append_prompt_ids(tokenizer, messages, cached)
        self.assertEqual(adapter.common_prefix_length(cached, appended), len(cached))
        self.assertEqual(tokenizer.decode(appended[len(cached):]),
                         '<end>\n<start>user\nNext question<end>\n<start>assistant\n<think>\n\n</think>\n\n')
        self.assertEqual(messages, original_messages)
        self.assertNotIn('__SEQUENTIAL_HOLE_BOUNDARY_', tokenizer.decode(appended))

    def test_suffix_boundary_collision_is_avoided_and_missing_marker_rejected(self):
        tokenizer = Tokenizer()
        messages = [{'role':'user','content':'__SEQUENTIAL_HOLE_BOUNDARY_0__'},
                    {'role':'assistant','content':'0'}, {'role':'user','content':'Next'}]
        ids = adapter.append_prompt_ids(tokenizer, messages, [42])
        self.assertEqual(ids[0], 42)
        self.assertNotIn('__SEQUENTIAL_HOLE_BOUNDARY_', tokenizer.decode(ids[1:]))
        tokenizer.apply_chat_template = Mock(return_value='template discarded the content')
        with self.assertRaisesRegex(ValueError, 'CHAT_TEMPLATE_BOUNDARY_NOT_PRESERVED'):
            adapter.append_prompt_ids(tokenizer, messages, [42])

    def test_all_mask_modes_are_forwarded_with_same_prompt(self):
        histories = []
        for mode in (0, 1, 2):
            result, session, _, _, maker = self.run_fake(
                [('"a"', 'eos')], [{'status': 'need_input'}, {'status': 'success', 'value': 'a'}], mode=mode)
            self.assertEqual(maker.call_args.args[3], mode)
            self.assertEqual(maker.call_args.kwargs['temperature'], .6)
            self.assertEqual(result['mask_mode'], mode)
            histories.append(session.tokenizer.templates)
        self.assertEqual(histories[0], histories[1])
        self.assertEqual(histories[1], histories[2])

    def test_context_exhaustion_before_model_and_mask(self):
        result, session, runtime, _, maker = self.run_fake([], [{'status': 'need_input'}], context=1)
        self.assertEqual(result['result']['code'], 'CONTEXT_LIMIT_EXCEEDED')
        self.assertFalse(result['trace'][0]['model_call_started'])
        self.assertEqual(runtime.sent, [])
        self.assertEqual(session.calls, [])
        maker.assert_not_called()

    def test_budget_exhaustion_does_not_commit_partial_answer(self):
        result, session, runtime, _, _ = self.run_fake(
            [('"a"', 'token_limit')], [{'status': 'need_input'}], budget=3)
        self.assertEqual(result['result']['code'], 'DOCUMENT_TOKEN_LIMIT_EXCEEDED')
        self.assertEqual(runtime.sent, [])
        self.assertEqual(len(session.calls), 1)

    def test_failure_prose_and_non_json_are_invalid_without_retry(self):
        for wire in ('!FAIL EVIDENCE_MISSING', 'Sorry', '{"x":1,"x":2}', 'NaN'):
            result, session, runtime, _, _ = self.run_fake(
                [(wire, 'eos')], [{'status': 'need_input'}], mode=0)
            self.assertEqual(result['result']['code'], 'MODEL_OUTPUT_INVALID')
            self.assertEqual(runtime.sent, [])
            self.assertEqual(len(session.calls), 1)

    def test_no_aggregate_cap_and_actual_context_mask_capacity(self):
        result, session, _, _, maker = self.run_fake(
            [('"a"', 'eos')], [{'status': 'need_input'}, {'status': 'success', 'value': 'a'}], budget=None)
        self.assertEqual(session.budgets, [None])
        self.assertEqual(maker.call_args.args[2], session.context - len(session.calls[0]['input_ids']))
        self.assertIsNone(result['final_token_budget'])

    def test_compile_rejection_and_deterministic_plan_do_not_call_model(self):
        ready = prepared()
        ready['compiled'] = {'status': 'error', 'code': 'UNSUPPORTED_COMBINATION'}
        session = Session([])
        with patch.object(adapter, 'make_engine') as maker:
            result = adapter.generate_sequential(session, ready, Mock())
        self.assertEqual(result['result']['code'], 'UNSUPPORTED_COMBINATION')
        self.assertEqual(result['messages'], [])
        maker.assert_not_called()
        result, session, _, _, maker = self.run_fake([], [{'status':'success', 'value':None}])
        self.assertEqual(result['generated_tokens'], 0)
        self.assertEqual(session.calls, [])
        maker.assert_not_called()

    def test_exception_retains_partial_metrics_and_closes_engine(self):
        session = Session([])
        engine = self.setup_engine()
        def fail(*args, **kwargs):
            session.calls.append(dict(output_ids=[49], finish_reason='context_limit'))
            raise RuntimeError('model failed')
        session.generate = Mock(side_effect=fail)
        with patch.object(adapter, 'RuntimeSession', return_value=Runtime([{'status':'need_input'}])), \
             patch.object(adapter, 'prompt_packet', side_effect=packet), \
             patch.object(adapter, 'make_engine', return_value=engine):
            with self.assertRaisesRegex(RuntimeError, 'model failed'):
                adapter.generate_sequential(session, prepared(), Mock())
        self.assertEqual(session.calls[0]['mask_metrics'], engine.metrics)
        self.assertEqual(session.calls[0]['hole']['protocol'], adapter.PROTOCOL)
        self.assertEqual(len(session.calls[0]['conversation_messages']), 1)
        engine.close.assert_called_once()

    def test_contract_version_is_checked_and_absence_is_compatible(self):
        for contract in (None, {'version': adapter.PROTOCOL}, {'version': 'future'}, 'malformed'):
            ready = prepared()
            ready['compiled'] = {'status':'error', 'code':'UNSUPPORTED_COMBINATION'}
            if contract is not None:
                ready['compiled']['sequential_prompt_contract'] = contract
            if contract is None or contract == {'version': adapter.PROTOCOL}:
                result = adapter.generate_sequential(Session([]), ready, Mock())
                self.assertEqual(result['result']['code'], 'UNSUPPORTED_COMBINATION')
            else:
                with self.assertRaisesRegex(ValueError, 'UNSUPPORTED_SEQUENTIAL_PROMPT_CONTRACT'):
                    adapter.generate_sequential(Session([]), ready, Mock())

    def test_greedy_measurement_uses_raw_logits_not_temperature(self):
        session = Session([('"x"','eos')])
        session.config.update(do_sample=False, temperature=.2)
        with patch.object(adapter, 'RuntimeSession', return_value=Runtime([
                {'status':'need_input'}, {'status':'success','value':'x'}])), \
             patch.object(adapter, 'prompt_packet', side_effect=packet), \
             patch.object(adapter, 'make_engine', return_value=self.setup_engine()) as maker:
            adapter.generate_sequential(session, prepared(), Mock())
        self.assertEqual(maker.call_args.kwargs['temperature'], 0.0)

    def compile_case(self, case):
        from implementation.run_semantic_tasks import COMPILER, RUNTIME, compile_schema, exact_json
        if not COMPILER.exists() or not RUNTIME.exists():
            self.skipTest('Native compiler/runtime not built')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'schema.json'
            path.write_text(exact_json(case['schema']))
            compiled = compile_schema(path, case['max_output_bytes'], case.get('numeric_profile'),
                                      case.get('generation_limits'), use_cache=False)
        self.assertEqual(compiled['status'], 'compiled', (case['id'], compiled))
        return dict(case=case, compiled=compiled, compile_seconds=0)

    def test_all_success_semantic_fixtures_and_original_benchmark_scripts(self):
        from implementation.run_semantic_tasks import exact_json, parse_json
        from implementation.run_benchmark_tasks import calendar_case, telemetry_case, spores_case, cheese_case, scores_case
        cases = json.loads((Path(__file__).parents[1] / 'tasks/semantic_tasks.json').read_text())['cases']
        cases = [c for c in cases if c['expected']['status'] == 'success']
        cases += [factory() for factory in (calendar_case, telemetry_case, spores_case, cheese_case, scores_case)]
        for case in cases:
            with self.subTest(case=case['id']):
                ready = self.compile_case(case)
                session = Session([(exact_json(s['response']), 'eos') for s in case['script']])
                with patch.object(adapter, 'make_engine', return_value=self.setup_engine()):
                    result = adapter.generate_sequential(session, ready, Mock(), final_budget=None)
                self.assertEqual(result['result']['status'], 'success', result['result'])
                self.assertTrue(result['schema_valid'])
                self.assertEqual(result['result']['value'], parse_json(exact_json(case['expected']['value'])))
                self.assertEqual([(t['packet']['target'], t['packet']['breakpoint']) for t in result['trace']],
                                 [(s['path'], s['kind']) for s in case['script']])
                self.assertEqual(len(session.calls), len(case['script']))

    def test_harder_dynamic_keys_uniqueness_matching_and_numeric_domains(self):
        from implementation.probe_generation import steer, canonical_wire
        schemas_and_values = [
            ({'type':'array','items':{'type':'string','pattern':'^[abc]$'},'uniqueItems':True,
              'contains':{'const':'a'},'minItems':3,'maxItems':3,'minContains':1,'maxContains':1}, ['a','b','c']),
            ({'type':'object','propertyNames':{'enum':['a','bbbb']},
              'additionalProperties':{'const':0},'minProperties':2,'maxProperties':2}, {'a':0,'bbbb':0}),
            ({'type':'object','properties':{'n':{'type':'string','minLength':1}},
              'patternProperties':{'^x_':{'type':'boolean'}},'propertyNames':{'enum':['n','x_a','o']},
              'additionalProperties':{'type':'null'},'required':['n'],'minProperties':3,'maxProperties':3},
             {'n':'a','x_a':True,'o':None}),
            ({'type':'array','items':{'type':'integer','minimum':0,'maximum':3},'uniqueItems':True,
              'contains':{'minimum':2},'minItems':2,'maxItems':3,'minContains':1,'maxContains':1}, [3,1,0]),
        ]
        from implementation.headroom_replay_ours import NUMERIC_PROFILE
        for index, (schema, candidate) in enumerate(schemas_and_values):
            with self.subTest(index=index):
                case = dict(id=f'hard-sequential-{index}', schema=schema, task='Generate the requested fixture.',
                            source='', max_output_bytes=1000, numeric_profile=NUMERIC_PROFILE)
                ready = self.compile_case(case)
                pending = {}
                def make(holes, decision, *args, **kwargs):
                    pending['decision'] = decision
                    return self.setup_engine()
                def outputs():
                    while True:
                        yield canonical_wire(steer(candidate, pending['decision'])), 'eos'
                session = Session(outputs())
                with patch.object(adapter, 'make_engine', side_effect=make):
                    result = adapter.generate_sequential(session, ready, Mock(), final_budget=None)
                self.assertEqual(result['result']['value'], candidate)
                self.assertTrue(result['schema_valid'])
                self.assertTrue(all(t['packet']['runtime_decision'] for t in result['trace']))

    def test_full_mask_unavailable_is_explicit_without_model_call(self):
        session = Session([])
        with patch.object(adapter, 'RuntimeSession', return_value=Runtime([{'status':'need_input'}])), \
             patch.object(adapter, 'prompt_packet', side_effect=packet), \
             patch.object(adapter, 'make_engine', side_effect=ValueError('FULL_HOLE_MASK_UNAVAILABLE')):
            result = adapter.generate_sequential(session, prepared(), Mock())
        self.assertEqual(result['result']['code'], 'FULL_HOLE_MASK_UNAVAILABLE')
        self.assertFalse(result['trace'][0]['model_call_started'])
        self.assertEqual(session.calls, [])
        self.assertEqual(result['mask_metrics']['steps'], 0)

    def test_aggregate_mass_is_weighted_by_steps_not_holes(self):
        result = adapter.aggregate_mask_metrics([
            {'mask_metrics':dict(steps=2, removed_mass_sum=.6, removed_mass_max=.4,
                                 argmax_blocked_steps=1, syntax_removed_mass_sum=.2,
                                 additional_constraint_mass_sum=.4)},
            {'mask_metrics':dict(steps=1, removed_mass_sum=.9, removed_mass_max=.9,
                                 argmax_blocked_steps=1, syntax_removed_mass_sum=.3,
                                 additional_constraint_mass_sum=.6)},
            {'mask_setup_error':'FULL_HOLE_MASK_UNAVAILABLE'}])
        self.assertEqual(result['steps'], 3)
        self.assertEqual(result['removed_mass_sum'], 1.5)
        self.assertEqual(result['removed_mass_mean'], .5)
        self.assertEqual(result['removed_mass_max'], .9)
        self.assertEqual(result['argmax_blocked_steps'], 2)
        self.assertEqual(result['additional_constraint_mass_sum'], 1.0)

    def test_native_runtime_rejects_out_of_domain_without_retry(self):
        from implementation.run_semantic_tasks import COMPILER, RUNTIME
        if not COMPILER.exists() or not RUNTIME.exists():
            self.skipTest('Native compiler/runtime not built')
        ready = prepare_ours({'enum': ['a', 'b']}, 'Choose the applicable value.', 'native-modes')
        self.assertEqual(ready['compiled']['status'], 'compiled')
        for mode in (0, 1):
            session = Session([('9', 'eos')])
            with patch.object(adapter, 'make_engine', return_value=self.setup_engine()):
                result = adapter.generate_sequential(session, ready, Mock(), mask_mode=mode)
            self.assertEqual(result['result']['status'], 'error')
            self.assertEqual(result['result']['code'], 'MODEL_OUTPUT_INVALID')
            self.assertEqual(len(session.calls), 1)
            self.assertEqual(result['output'], '')

    def test_native_sequential_roundtrip_preserves_answers(self):
        from implementation.run_semantic_tasks import COMPILER, RUNTIME
        if not COMPILER.exists() or not RUNTIME.exists():
            self.skipTest('Native compiler/runtime not built')
        schema = dict(type='object', properties=dict(a=dict(enum=['x','y']), b=dict(enum=['x','y'])),
                      required=['a','b'], additionalProperties=False)
        ready = prepare_ours(schema, 'Choose x then y.', 'native-roundtrip')
        session = Session([('0','eos'), ('1','eos')])
        with patch.object(adapter, 'make_engine', return_value=self.setup_engine()):
            result = adapter.generate_sequential(session, ready, Mock())
        self.assertEqual(result['result']['value'], {'a':'x','b':'y'})
        self.assertTrue(result['schema_valid'])
        self.assertEqual([m['role'] for m in result['messages']], ['user','assistant','user','assistant'])


if __name__ == '__main__':
    unittest.main()


class StrictSequentialTests(unittest.TestCase):
    def linked(self, allowance=6):
        engine = SimpleNamespace(kind='prepared-native', metrics={}, close=Mock())
        return SimpleNamespace(artifact={'max_output_bytes': 100000}, manifest={'status': 'certified'},
            token_allowance=Mock(return_value=allowance), make_engine=Mock(return_value=engine))

    def run_strict(self, outputs, decisions, *, mode=2, context=100000, allowance=6):
        session = Session(outputs, context)
        runtime = Runtime(decisions)
        linked = self.linked(allowance)
        with patch.object(adapter, 'prepare_strict', return_value=linked) as prepare, \
             patch.object(adapter, 'RuntimeSession', return_value=runtime), \
             patch.object(adapter, 'prompt_packet', side_effect=packet), \
             patch.object(adapter, 'make_engine', side_effect=AssertionError('No lazy masks')):
            result = adapter.generate_sequential(session, prepared(), Mock(), None,
                strict=True, mask_mode=mode, completion_policy={'max_value_bytes': 32})
        return result, session, runtime, linked, prepare

    def test_independent_allowances_cannot_starve_later_holes(self):
        result, session, runtime, linked, prepare = self.run_strict(
            [('"abc"', 'eos'), ('"def"', 'eos')],
            [{'status':'need_input'}, {'status':'need_input'}, {'status':'success','value':['abc','def']}])
        self.assertEqual(session.budgets, [6, 6])
        self.assertEqual(result['generated_tokens'], 12)
        self.assertIsNone(result['final_token_budget'])
        self.assertEqual(result['completion_guarantee'], 'schema-level-bounded-v1')
        self.assertEqual(runtime.sent, ['abc','def'])
        self.assertEqual(prepare.call_count, 1)
        self.assertEqual(linked.make_engine.call_count, 2)

    def test_context_is_operational_and_does_not_shrink_certified_allowance(self):
        result, session, _, linked, _ = self.run_strict(
            [('"x"', 'context_limit')], [{'status':'need_input'}], allowance=1000000)
        self.assertEqual(session.budgets, [1000000])
        self.assertEqual(result['result']['code'], 'CONTEXT_LIMIT_EXCEEDED')
        self.assertLess(result['trace'][0]['prompt_stats']['available_context_tokens'], 1000000)
        self.assertEqual(result['trace'][0]['hole_token_allowance'], 1000000)

    def test_full_mask_local_exhaustion_is_a_certificate_violation(self):
        result, session, runtime, _, _ = self.run_strict(
            [('"abcd"','token_limit')], [{'status':'need_input'}])
        self.assertEqual(result['result']['code'], 'COMPLETION_INVARIANT_VIOLATION')
        self.assertEqual(runtime.sent, [])
        self.assertEqual(len(session.calls), 1)

    def test_weak_modes_remain_controls_not_completion_guarantees(self):
        for mode in (0, 1):
            result, session, _, _, _ = self.run_strict(
                [('"abcd"','token_limit')], [{'status':'need_input'}], mode=mode)
            self.assertEqual(result['result']['code'], 'HOLE_TOKEN_LIMIT_EXCEEDED')
            self.assertIsNone(result['completion_guarantee'])
            self.assertEqual(session.budgets, [6])

    def test_uncertified_preparation_never_starts_runtime_or_model(self):
        session = Session([])
        with patch.object(adapter, 'prepare_strict', side_effect=ValueError('Unknown plan node')), \
             patch.object(adapter, 'RuntimeSession') as runtime:
            result = adapter.generate_sequential(session, prepared(), Mock(), None, strict=True)
        self.assertEqual(result['result']['code'], 'COMPLETION_UNCERTIFIED')
        self.assertEqual(result['result']['phase'], 'strict_preparation')
        self.assertEqual(session.calls, [])
        runtime.assert_not_called()

    def test_strict_rejects_shared_answer_budget_configuration(self):
        with self.assertRaisesRegex(ValueError, 'independent hole allowances'):
            adapter.generate_sequential(Session([]), prepared(), Mock(), 4096, strict=True)


class AdversarialNativeSession(Session):
    """No learned model: always prefers continuation over EOS, using real masks."""
    def __init__(self, context=100000):
        super().__init__([], context)
        self.eos_id = 256

    def generate(self, ids, budget, *, phase, engine):
        import torch
        self.budgets.append(budget)
        self.counters['prefill_input_tokens'] += len(ids) - adapter.common_prefix_length(ids, self.ids)
        output = []
        finish = 'token_limit'
        for _ in range(budget):
            if len(ids) + len(output) + 1 > self.context:
                finish = 'context_limit'
                break
            logits = torch.zeros(257)
            engine.mask(logits)
            allowed = torch.isfinite(logits)
            self.assert_nonempty(allowed)
            # Keep emitting 'a' whenever legal; then the required b/quote. Never
            # select EOS while any ordinary token remains admissible.
            preference = [ord('a'), ord('b'), ord('"')] + list(range(256)) + [256]
            token = next(t for t in preference if allowed[t])
            output.append(token)
            engine.accept(token)
            if token == self.eos_id:
                finish = 'eos'
                break
        wire_ids = output[:-1] if finish == 'eos' else output
        self.ids = list(ids) + wire_ids
        call = dict(output_ids=output, input_ids=list(ids), finish_reason=finish, phase=phase)
        self.calls.append(call)
        return call

    def assert_nonempty(self, allowed):
        if not allowed.any():
            raise AssertionError('Admitted native mask reached an empty state')


class NativeStrictCompletionTests(unittest.TestCase):
    def test_adversarial_continuation_finishes_every_hole_without_shared_budget(self):
        from implementation.run_semantic_tasks import COMPILER, RUNTIME
        from implementation.live_comparison import HoleMasks
        if not COMPILER.exists() or not RUNTIME.exists():
            self.skipTest('Native compiler/runtime not built')
        value_schema = dict(type='string', pattern='^a*b$', maxLength=4)
        schema = dict(type='object', properties={'first':value_schema, 'second':value_schema},
                      required=['first','second'], additionalProperties=False)
        with patch('implementation.headroom_replay_ours.MAX_OUTPUT_BYTES', 100000000):
            ready = prepare_ours(schema, 'Generate two valid strings.', 'adversarial-native')
        self.assertEqual(ready['compiled']['status'], 'compiled')
        session = AdversarialNativeSession()
        with tempfile.TemporaryDirectory() as directory:
            vocabulary = Path(directory)/'vocabulary.json'
            vocabulary.write_text(json.dumps(dict(vocabulary=[[i] for i in range(256)] + [[]], eos_id=256)))
            holes = HoleMasks(vocabulary, session.tokenizer, 257, max_value_bytes=32)
            try:
                result = adapter.generate_sequential(session, ready, holes, None, strict=True,
                    completion_policy={'max_value_bytes':32}, measure_mass=True)
            finally:
                holes.close()
        self.assertEqual(result['result']['status'], 'success', result)
        self.assertTrue(result['schema_valid'])
        self.assertEqual(result['result']['value'], {'first':'aaab','second':'aaab'})
        self.assertEqual(len(session.calls), 2)
        self.assertTrue(all(c['finish_reason'] == 'eos' for c in session.calls))
        self.assertEqual(session.budgets[0], session.budgets[1])
        self.assertIsNone(result['final_token_budget'])
        self.assertEqual(result['retries'], 0)
        self.assertGreater(result['mask_metrics']['steps'], 0)
