"""Timing boundaries, mask diagnostics and failure preservation without a GPU."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch

from implementation.resident_experiment import MeasuredMask, evaluate, preparation_failure


class Session:
    def __init__(self, model, tokenizer, name, **kwargs):
        self.tokenizer = tokenizer
        self.calls, self.counters, self.config = [], {}, {}
        self.eos = {1}
        self.cache = self.logits = None
    def sync(self):pass
    def measured_components(self):return {}
    def generate(self, ids, budget, **kwargs):
        self.calls.append(dict(phase='final', input_ids=ids, output_ids=[0, 1], finish_reason='eos'))
        return self.calls[-1]


class Tokenizer:
    def apply_chat_template(self, *args, **kwargs):return [7]
    def decode(self, ids, **kwargs):return 'null'


class ResidentTests(unittest.TestCase):
    task = dict(id='test', schema={'type':'null'}, input={'prompt_or_description':'Return null'})

    def test_explicit_model_identity_reaches_session_and_result(self):
        names = []
        class NamedSession(Session):
            def __init__(self, model, tokenizer, name, **kwargs):
                names.append(name)
                super().__init__(model, tokenizer, name, **kwargs)
        row = evaluate(self.task, 'unconstrained', None, None, None, Tokenizer(),
            SimpleNamespace(seed_phase=lambda _:None), NamedSession, 300, 0,
            model_id='Qwen/Qwen3-14B', model_revision='a'*40, weight_precision='nf4')
        self.assertEqual(names,['Qwen/Qwen3-14B'])
        self.assertEqual(row['model'],'Qwen/Qwen3-14B')
        self.assertEqual(row['model_revision'],'a'*40)
        self.assertEqual(row['weight_precision'],'nf4')
        self.assertTrue(row['precision']['quantization']['load_in_4bit'])

    def test_decoding_settings_and_baseline_diagnostics(self):
        from implementation.resident_experiment import SAMPLING, sampling_config
        self.assertEqual(sampling_config(), SAMPLING)
        with self.assertRaisesRegex(ValueError, 'UNKNOWN_DECODING'):
            evaluate(self.task, 'unconstrained', None, None, None, Tokenizer(),
                     None, Session, 300, 0, decoding='typo')
        for decoding in ('sampled', 'greedy'):
            seen = []
            class ConfigSession(Session):
                def generate(self, *args, **kwargs):
                    seen.append(dict(self.config))
                    engine = kwargs['engine']
                    engine.mask(torch.tensor([1., 2.]))
                    return super().generate(*args, **kwargs)
            class Mask:
                def mask(self, logits):logits[0] = -float('inf')
            baselines = SimpleNamespace(instantiate=lambda *args:Mask())
            row = evaluate(self.task, 'xgrammar_ordered', None, baselines, None,
                Tokenizer(), SimpleNamespace(seed_phase=lambda _:None), ConfigSession,
                300, 0, decoding=decoding)
            self.assertEqual(row['status'], 'valid_completion')
            self.assertFalse(row['baseline_forced_tokens'])
            self.assertEqual(row['sampling'], seen[0])
            self.assertEqual(row['decoding'], decoding)
            self.assertEqual(seen[0]['do_sample'], decoding == 'sampled')
            temperature = .6 if decoding == 'sampled' else 1.
            expected = torch.softmax(torch.tensor([1., 2.])/temperature, dim=-1)[0].item()
            self.assertAlmostEqual(row['mask_metrics']['removed_mass_sum'], expected)
            if decoding == 'greedy':
                self.assertEqual(row['mask_metrics']['distribution'], 'raw_logit_softmax_for_greedy')
        self.assertTrue(SAMPLING['do_sample'])

    def test_unconstrained_timers_include_prompt_before_validation(self):
        marks = iter([1., 2., 5., 6., 8., 9.])
        with patch('implementation.resident_experiment.time.monotonic', side_effect=lambda:next(marks)), \
             patch('implementation.resident_experiment.MemoryProbe', return_value=SimpleNamespace(finish=lambda:{})), \
             patch('implementation.semantic_scoring.score', return_value={'status':'not_scored'}):
            row = evaluate(self.task, 'unconstrained', None, None, None, Tokenizer(),
                           SimpleNamespace(seed_phase=lambda _:None), Session, 300, 0)
        self.assertEqual(row['status'], 'valid_completion')
        self.assertEqual(row['timing']['initialization_seconds'], 1)
        self.assertEqual(row['timing']['generation_seconds'], 3)
        self.assertEqual(row['timing']['resident_request_seconds'], 4)
        self.assertEqual(row['timing']['validation_seconds'], 2)

    def test_generator_memory_is_separate_from_validator_memory(self):
        probes = [SimpleNamespace(finish=lambda: {'peak': 100}),
                  SimpleNamespace(finish=lambda: {'peak': 900})]
        with patch('implementation.resident_experiment.MemoryProbe', side_effect=probes):
            row = evaluate(self.task, 'unconstrained', None, None, None, Tokenizer(),
                           SimpleNamespace(seed_phase=lambda _:None), Session, 300, 0)
        self.assertEqual(row['cpu_memory']['peak'], 100)
        self.assertEqual(row['validation_cpu_memory']['peak'], 900)
        self.assertEqual(row['cpu_memory_scope'], 'request_setup_and_generation_excluding_validation')

    def test_stream_interface_routes_and_separates_validation(self):
        calls=[]
        def generate(session, task, *, task_id, observer, prompt_style, schema_context):
            self.assertEqual(prompt_style, 'upstream')
            calls.append((task,task_id))
            for event in ('generator_ready','generation_done','validation_start','validation_done'):
                observer(event)
            return dict(result={'status':'success','value':None},output='null',schema_valid=True)
        artifact=SimpleNamespace(generate_stream=generate,
            _holes=SimpleNamespace(client=SimpleNamespace(command=lambda **kw:{})))
        row=evaluate(self.task,'ours',artifact,None,None,Tokenizer(),
            SimpleNamespace(seed_phase=lambda _:None),Session,300,0,interface='json_stream')
        self.assertEqual(calls,[('Return null','test')])
        self.assertEqual(row['generation_interface'],'json_stream')
        self.assertEqual(row['status'],'valid_completion')
        self.assertIsNotNone(row['timing']['validation_seconds'])
        self.assertIsNotNone(row['timing']['generation_seconds'])

    def test_greedy_reaches_each_ours_interface_without_prompt_changes(self):
        for interface in ('questions', 'json_stream', 'semantic_questions'):
            seen = []
            def generate(session, task, *, task_id, observer, **kwargs):
                seen.append((dict(session.config), task, kwargs))
                for event in ('generator_ready', 'generation_done', 'validation_start', 'validation_done'):
                    observer(event)
                return dict(result={'status':'success', 'value':None}, output='null', schema_valid=True)
            artifact = SimpleNamespace(generate=generate, generate_stream=generate,
                generate_semantic=generate, _holes=SimpleNamespace(client=SimpleNamespace(command=lambda **kw:{})))
            row = evaluate(self.task, 'ours', artifact, None, None, Tokenizer(),
                SimpleNamespace(seed_phase=lambda _:None), Session, 300, 0,
                interface=interface, decoding='greedy')
            self.assertEqual(row['status'], 'valid_completion')
            self.assertFalse(seen[0][0]['do_sample'])
            self.assertEqual(seen[0][1], 'Return null')
            self.assertEqual(seen[0][2], {'prompt_style':'upstream', 'schema_context':'include'} if interface == 'json_stream' else
                             {'schema_context':'include', 'context_mode':'preserve'} if interface == 'semantic_questions' else {})

    def test_omitted_schema_routes_only_to_semantic_interface(self):
        for interface in ('questions',):
            with self.assertRaisesRegex(ValueError, 'OMIT_REQUIRES'):
                evaluate(self.task, 'ours', None, None, None, Tokenizer(), None,
                         Session, 300, 0, interface=interface, schema_context='omit')
        def generate(session, task, *, task_id, observer, schema_context, context_mode):
            self.assertEqual(context_mode, 'preserve')
            self.assertEqual(schema_context, 'omit')
            return dict(result={'status':'success', 'value':None}, output='null', schema_valid=True)
        artifact = SimpleNamespace(generate_semantic=generate,
            _holes=SimpleNamespace(client=SimpleNamespace(command=lambda **kw:{})))
        row = evaluate(self.task, 'ours', artifact, None, None, Tokenizer(),
            SimpleNamespace(seed_phase=lambda _:None), Session, 300, 0,
            interface='semantic_questions', schema_context='omit')
        self.assertEqual(row['schema_context'], 'omit')
        self.assertEqual(row['status'], 'valid_completion')

    def test_default_semantic_admission_refusal_is_not_a_runtime_failure(self):
        from implementation.context_admission import ContextAdmissionError
        certificate = dict(required_context_tokens=40000, context_limit=32768)
        def generate(session, task, *, context_mode, **kwargs):
            self.assertEqual(context_mode, 'preserve')
            self.assertEqual(session.calls, [])
            raise ContextAdmissionError(certificate)
        row = evaluate(self.task, 'ours', SimpleNamespace(generate_semantic=generate,
                       _holes=SimpleNamespace(client=SimpleNamespace(command=lambda **kw: {}))),
                       None, None, Tokenizer(), SimpleNamespace(seed_phase=lambda _: None),
                       Session, 300, 0, interface='semantic_questions', schema_context='omit')
        self.assertEqual(row['status'], 'execution_configuration_rejection')
        self.assertFalse(row['generation_ran'])
        self.assertEqual(row['context_certificate'], certificate)

    def test_stream_setup_failure_is_not_model_generation(self):
        def generate(session, task, *, task_id, observer, prompt_style, schema_context):
            session.calls.append(dict(output_ids=[],model_call_started=False))
            return dict(result={'status':'error','phase':'stream_setup',
                                'code':'STREAM_OPERATOR_UNSUPPORTED'},schema_valid=None)
        artifact=SimpleNamespace(generate_stream=generate)
        row=evaluate(self.task,'ours',artifact,None,None,Tokenizer(),
            SimpleNamespace(seed_phase=lambda _:None),Session,300,0,interface='json_stream')
        self.assertEqual(row['status'],'preparation_failure')
        self.assertFalse(row['generation_ran'])
        self.assertNotIn('native_cache_stats',row)

    def test_rejection_is_not_a_generation_timeout(self):
        error = ValueError('SCHEMA_PREPARATION_FAILED: {"status":"rejected","code":"UNSUPPORTED"}')
        self.assertEqual(preparation_failure(error)['status'], 'compiler_rejection')
        actual = ValueError('SCHEMA_PREPARATION_FAILED: {"status":"error","code":"UNSUPPORTED_FEATURE"}')
        self.assertEqual(preparation_failure(actual)['status'], 'compiler_rejection')
        self.assertEqual(preparation_failure(ValueError('broken loader'))['status'], 'preparation_failure')

    def test_fieldwise_token_certification_refusal_is_a_compiler_rejection(self):
        from implementation.completion_certificate import CompletionUncertified
        reason = 'TOKEN_FIELDWISE_COMPLETION_UNCERTIFIED'
        row = preparation_failure(CompletionUncertified(reason, '#/items'))
        self.assertEqual(row['status'], 'compiler_rejection')
        self.assertEqual(row['error'], reason)
        self.assertEqual(row['error_type'], 'CompletionUncertified')
        self.assertEqual(row['detail'], dict(phase='aot_token_certification',
                                           code=reason, path='#/items'))
        self.assertEqual(preparation_failure(ValueError(reason))['status'], 'preparation_failure')

    def test_mass_uses_unfiltered_logits_and_does_not_consume_twice(self):
        class Engine:
            def __init__(self):self.mask_calls=0;self.tokens=[]
            def mask(self, logits):self.mask_calls+=1;logits[1]=-float('inf')
            def accept(self, token):self.tokens.append(token)
        engine = Engine()
        measured = MeasuredMask(engine, {2}, .6)
        original = torch.tensor([1., 2., 3.])
        logits = original.clone()
        measured.mask(logits)
        measured.accept(2)
        expected = torch.softmax(original/.6, dim=-1)[1].item()
        self.assertAlmostEqual(measured.metrics['removed_mass_sum'], expected)
        self.assertEqual(engine.mask_calls, 1)
        self.assertEqual(engine.tokens, [2])
        self.assertTrue(measured.steps[0]['eos_allowed'])
        self.assertEqual(logits[[0,2]].tolist(), original[[0,2]].tolist())

    def test_timeout_keeps_partial_output_and_distinct_status(self):
        class TimeoutSession(Session):
            def generate(self, *args, **kwargs):
                self.calls.append(dict(phase='final', output_ids=[0]))
                raise RuntimeError('request_deadline')
        row = evaluate(self.task, 'unconstrained', None, None, None, Tokenizer(),
                       SimpleNamespace(seed_phase=lambda _:None), TimeoutSession, 300, 0)
        self.assertEqual(row['status'], 'generation_deadline')
        self.assertEqual(row['partial_output'], 'null')
        self.assertIsNone(row['timing']['validation_seconds'])

    def test_forced_baseline_option_rejects_wrong_system_before_setup(self):
        for system in ('ours', 'unconstrained'):
            with self.assertRaisesRegex(ValueError, 'FORCED_BASELINE_REQUIRES'):
                evaluate(self.task, system, None, None, None, Tokenizer(), None,
                         Session, 300, 0, baseline_forced_tokens=True)
        with self.assertRaisesRegex(ValueError, 'must be a boolean'):
            evaluate(self.task, 'xgrammar_ordered', None, None, None, Tokenizer(), None,
                     Session, 300, 0, baseline_forced_tokens=1)

    def test_forced_baselines_execute_native_matchers_and_report_actual_work(self):
        import json
        import xgrammar as xgr
        import llguidance
        from implementation.resident_experiment import BaselineArtifacts
        from implementation.tests.test_forced_baseline_generation import CPUSession, Tokenizer as ByteTokenizer
        from implementation.forced_baseline_generation import generate_forced_baseline
        class ChatTokenizer(ByteTokenizer):
            def apply_chat_template(self,*args,**kwargs):return [42]
        tokenizer=ChatTokenizer()
        class NativeSession(CPUSession):
            def __init__(self,model,tokenizer,name,**kwargs):super().__init__(tokenizer)
            def measured_components(self):return dict(self.component_times)
            def generate(self,*args,**kwargs):raise AssertionError('Legacy generation was called')
        info=xgr.TokenizerInfo(tokenizer.tokens,stop_token_ids=[256])
        baselines=BaselineArtifacts.__new__(BaselineArtifacts)
        baselines.info=info;baselines.vocab_size=len(tokenizer.tokens);baselines.eos={256}
        compiled=xgr.GrammarCompiler(info,max_threads=1).compile_json_schema(
            self.task['schema'],any_order=False,strict_mode=False)
        llinfo=llguidance.LLTokenizer(llguidance.TokenizerWrapper(tokenizer))
        lltemplate=SimpleNamespace(info=llinfo,primary_eos=256,eos={256},
            matcher=llguidance.LLMatcher(llinfo,llguidance.LLMatcher.grammar_from_json_schema(
                json.dumps(self.task['schema']))))
        # Use the actual llguidance engine methods on a reusable template.
        from benchmarking.grammar_headroom.structured_generation_session import LLGuidanceEngine
        llengine=LLGuidanceEngine.__new__(LLGuidanceEngine)
        llengine.__dict__.update(lltemplate.__dict__)
        for system,artifact in [('xgrammar_ordered',compiled),('llguidance',llengine)]:
            with self.subTest(system=system), patch(
                    'implementation.forced_baseline_generation.generate_forced_baseline',
                    wraps=generate_forced_baseline) as route:
                rows=[evaluate(self.task,system,artifact,baselines,None,tokenizer,
                    SimpleNamespace(seed_phase=lambda _:None),NativeSession,300,0,
                    decoding='greedy',baseline_forced_tokens=True) for _ in range(2)]
                self.assertEqual(route.call_count,2)
                for row in rows:
                    self.assertEqual(row['status'],'valid_completion',row.get('error'))
                    self.assertEqual(row['output'],'null')
                    self.assertTrue(row['baseline_forced_tokens'])
                    self.assertEqual(row['sampled_tokens'],1) # EOS only
                    self.assertEqual(row['inserted_tokens'],4)
                    self.assertEqual(row['generated_tokens'],5)
                    self.assertEqual(row['mask_metrics']['steps'],1)
                    self.assertEqual(len(row['mask_metrics']['per_step']),1)
                    self.assertEqual(row['mask_metrics']['scope'],'sampled_positions_only')
                    self.assertEqual(row['work']['prefill_input_tokens'],5)
                    self.assertEqual(row['work']['decode_input_tokens'],0)
                    timing=row['timing']
                    self.assertGreaterEqual(timing['generation_seconds'],timing['forced_prefill_wall_seconds'])
                    self.assertGreaterEqual(timing['generation_seconds'],timing['forced_proposal_host_seconds'])
                    self.assertAlmostEqual(timing['resident_request_seconds'],
                        timing['initialization_seconds']+timing['generation_seconds'])
                    self.assertGreaterEqual(timing['validated_request_seconds'],timing['resident_request_seconds'])
                    self.assertIsNotNone(timing['validation_seconds'])
                class ContextLimitedSession(NativeSession):
                    def __init__(self,*args,**kwargs):
                        super().__init__(*args,**kwargs)
                        self.context=5 # prompt + forced null, no room for EOS
                failed=evaluate(self.task,system,artifact,baselines,None,tokenizer,
                    SimpleNamespace(seed_phase=lambda _:None),ContextLimitedSession,300,0,
                    decoding='greedy',baseline_forced_tokens=True)
                self.assertEqual(failed['partial_output'],'null')
                self.assertEqual(failed['sampled_tokens'],0)
                self.assertEqual(failed['inserted_tokens'],4)
                self.assertEqual(failed['mask_metrics']['steps'],0)
                self.assertIsNone(failed['timing']['validation_seconds'])
                self.assertNotEqual(failed['status'],'valid_completion')
        self.assertFalse(llengine.matcher.is_accepting()) # template not consumed


class RealVocabularySmoke(unittest.TestCase):
    def test_forced_baselines_with_real_qwen_tokenizer(self):
        from transformers import AutoTokenizer
        from implementation.resident_experiment import BaselineArtifacts, MODEL, REVISION
        from implementation.tests.test_forced_baseline_generation import CPUSession
        tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
        vocab_size=151936
        baselines=BaselineArtifacts(tokenizer,vocab_size,{151643,151645})
        class NativeSession(CPUSession):
            def __init__(self,model,tokenizer,name,**kwargs):
                super().__init__(tokenizer)
                self.eos={151643,151645}
            def forward(self,ids,kind='decode'):
                self.check(len(self.ids)+len(ids));self.ids.extend(ids)
                self.counters[kind+'_input_tokens']+=len(ids)
                self.counters['model_forward_calls']+=1
                self.logits=torch.zeros(vocab_size)
                self.logits[tokenizer.eos_token_id]=20
            def measured_components(self):return dict(self.component_times)
        task=ResidentTests.task
        for system in ('xgrammar_ordered','llguidance'):
            with self.subTest(system=system):
                artifact=baselines.prepare(system,task['schema'])
                row=evaluate(task,system,artifact,baselines,None,tokenizer,
                    SimpleNamespace(seed_phase=lambda _:None),NativeSession,300,0,
                    decoding='greedy',baseline_forced_tokens=True)
                self.assertEqual(row['status'],'valid_completion',row.get('error'))
                self.assertEqual(row['output'],'null')
                self.assertGreater(row['inserted_tokens'],0)
                self.assertEqual(row['sampled_tokens'],1)
                self.assertEqual(row['mask_metrics']['steps'],1)

    def test_five_configurations_with_real_masks_and_scripted_cpu_answers(self):
        import tempfile
        from pathlib import Path
        from transformers import AutoTokenizer
        from implementation.resident_experiment import BaselineArtifacts, SYSTEMS, MODEL, REVISION
        from implementation.prepared_schema import PreparedSchema
        from implementation.headroom_replay import export_vocabulary
        from implementation.experiment1_gpu import load_tasks
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
        task = next(t for t in load_tasks() if t['id']=='S11')
        from implementation.run_semantic_tasks import exact_json
        answer = {key:value['const'] for key,value in task['schema']['properties'].items() if 'const' in value}
        answer['shipping_method'] = 'ground'
        wire = exact_json(answer)
        vocab_size = 151936
        baselines = BaselineArtifacts(tokenizer, vocab_size, {151643,151645})
        class ScriptedSession(Session):
            def __init__(self,*args,**kw):
                super().__init__(*args,**kw)
                self.context = 40960
                self.ids = []
                self.eos = {151643,151645}
            def generate(self, ids, budget, *, phase, engine=None):
                from implementation.resident_experiment import MeasuredMask
                output = []
                if engine is None or isinstance(engine, MeasuredMask):
                    tokens = tokenizer.encode(wire, add_special_tokens=False)+[tokenizer.eos_token_id]
                    for token in tokens:
                        logits = torch.zeros(vocab_size)
                        if engine is not None:
                            engine.mask(logits)
                            if not torch.isfinite(logits[token]):raise AssertionError('scripted valid token blocked')
                            engine.accept(token)
                        output.append(token)
                else:
                    for _ in range(budget):
                        logits = torch.zeros(vocab_size)
                        engine.mask(logits)
                        token = tokenizer.eos_token_id if torch.isfinite(logits[tokenizer.eos_token_id]) else int(logits.argmax())
                        engine.accept(token)
                        output.append(token)
                        if token in self.eos:break
                    if output[-1] not in self.eos:raise AssertionError('hole did not terminate')
                call = dict(phase=phase, input_ids=list(ids), output_ids=output, finish_reason='eos')
                self.calls.append(call)
                return call
        with tempfile.TemporaryDirectory() as directory:
            vocabulary = Path(directory)/'vocabulary.json'
            export_vocabulary(baselines.info, tokenizer, baselines.eos, vocabulary)
            handle = PreparedSchema.prepare(task['schema'], vocabulary, tokenizer, vocab_size)
            try:
                for system in SYSTEMS:
                    artifact = handle if system=='ours' else None if system=='unconstrained' else baselines.prepare(system, task['schema'])
                    row = evaluate(task, system, artifact, baselines, None, tokenizer,
                                   SimpleNamespace(seed_phase=lambda _:None), ScriptedSession, 300, 0)
                    self.assertEqual(row['status'], 'valid_completion', row.get('error'))
                    self.assertGreaterEqual(row['timing']['generation_seconds'], 0)
                    self.assertIsNotNone(row['timing']['validation_seconds'])
            finally:handle.close()


if __name__ == '__main__':unittest.main()


class PairingTests(unittest.TestCase):
    def test_cold_and_resident_share_artifact_but_not_generation(self):
        import tempfile,json
        from pathlib import Path
        from unittest.mock import Mock
        from implementation.resident_experiment import run_paired
        handle=Mock()
        handle.timings={}
        baselines=Mock()
        baselines.instantiate.return_value.mask=lambda logits:None
        model=SimpleNamespace(device=torch.device('cpu'))
        model.eval=lambda:model
        def evaluated(*args,**kwargs):
            return dict(status='valid_completion',output='null',timing={'validated_request_seconds':1.})
        with tempfile.TemporaryDirectory() as directory, \
             patch('implementation.resident_experiment.SYSTEMS', ('ours',)), \
             patch('implementation.resident_experiment.MemoryProbe',return_value=SimpleNamespace(finish=lambda:{})), \
             patch('implementation.resident_experiment.PreparedSchema.prepare',return_value=handle) as prepare, \
             patch('implementation.resident_experiment.timed_session_class',return_value=Session), \
             patch('implementation.resident_experiment.evaluate',side_effect=evaluated) as evaluate_mock, \
             patch('torch.cuda.is_available',return_value=True), \
             patch('torch.cuda.device_count',return_value=1), \
             patch('torch.cuda.get_device_name',return_value='fake'), \
             patch('torch.cuda.synchronize'), \
             patch('transformers.AutoModelForCausalLM.from_pretrained',return_value=model):
            args=SimpleNamespace(output=Path(directory),generation_seconds=300,seed=0)
            tokenizer=Tokenizer();tokenizer.encode=lambda *a,**kw:[0]
            run_paired(args,[ResidentTests.task],tokenizer,SimpleNamespace(vocab_size=3),baselines,None,None)
            self.assertEqual(prepare.call_count,1)
            self.assertEqual(evaluate_mock.call_count,2)
            self.assertIs(evaluate_mock.call_args_list[0].args[2],evaluate_mock.call_args_list[1].args[2])
            cold=json.loads((args.output/'evaluations/test__ours__cold.json').read_text())
            warm=json.loads((args.output/'evaluations/test__ours__resident.json').read_text())
            self.assertEqual(warm['timing']['schema_preparation_seconds'],0)
            self.assertEqual(warm['preparation']['status'],'cache_hit')
            self.assertEqual(cold['seed'],warm['seed'])
            handle.close.assert_called_once()
