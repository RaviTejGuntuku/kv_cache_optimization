import json
from pathlib import Path
import tempfile
import unittest

from .schema_stress_protocol import StructureFiller, StudyFailure, compiler_schema, grid, parse_json, score


class SchemaStressTests(unittest.TestCase):
    def test_reasoning_budget_stop_preserves_partial_reasoning_without_final_generation(self):
        from .run_schema_stress import run_cell
        class TruncatedSession:
            calls=[]
            def start_reasoning(self,prompt,limit):
                self.calls.append(dict(phase='reasoning',output_ids=[1]*limit,
                                       text='Unfinished analysis',finish_reason='token_limit'))
                raise StudyFailure('incomplete','Reasoning did not reach its final-output boundary: token_limit')
        with tempfile.TemporaryDirectory() as tmp:
            row=run_cell(TruncatedSession(),dict(attempt_id='cutoff',setting=dict(structure=False,constrained=False)),
                         dict(type='integer'),Path(tmp),dict(reasoning=4,final=4))
        self.assertEqual(row['status'],'incomplete')
        self.assertEqual(row['reasoning'],'Unfinished analysis')
        self.assertEqual(row['final_tokens'],0)
        self.assertEqual(len(row['calls']),1)

    def test_prompted_reasoning_uses_eos_without_requiring_native_tags(self):
        from types import SimpleNamespace
        from .schema_stress_model import HFSession
        session=object.__new__(HFSession)
        session.model=SimpleNamespace(config=SimpleNamespace(model_type='mistral'))
        session.tokenizer=SimpleNamespace(apply_chat_template=lambda *a,**kw:[1])
        calls=[]
        def generate(ids,limit,**kwargs):
            calls.append(kwargs)
            return 'Required fields must be nested.',[2],'eos'
        session.generate=generate
        state=session.start_reasoning('Task',32)
        self.assertFalse(state['native'])
        self.assertEqual(state['reasoning'],'Required fields must be nested.')
        self.assertIsNone(calls[0]['stop_text'])

    def test_all_four_runner_paths_and_no_decoder_calls_when_off(self):
        from .run_schema_stress import run_cell
        class FakeSession:
            def __init__(self):
                self.calls=[]
                self.compilations=0
            def matcher(self, schema):
                self.compilations+=1
                return object()
            def start_reasoning(self, prompt, limit):
                self.calls.append(dict(phase='reasoning',output_ids=[1]))
                return dict(reasoning='First reason.',native=True,continuation_ids=[1])
            def decision_ids(self, state, question):
                return [2]
            def generate(self, ids, limit, **kwargs):
                text='7' if ids==[2] else '{"value":7}'
                self.calls.append(dict(phase=kwargs.get('phase','final'),output_ids=[3],text=text))
                return text,[3],'eos'
        schema=dict(type='object',properties={'value':dict(type='integer')},required=['value'],additionalProperties=False)
        with tempfile.TemporaryDirectory() as tmp:
            for structure in [False,True]:
                for constrained in [False,True]:
                    session=FakeSession()
                    cell=dict(attempt_id='test',setting=dict(structure=structure,constrained=constrained))
                    result=run_cell(session,cell,schema,Path(tmp),dict(reasoning=4,final=4))
                    self.assertEqual(result['status'],'valid')
                    self.assertEqual(len(session.calls),2)
                    self.assertEqual(session.compilations,1 if constrained else 0)

    def test_real_hf_cached_generation_and_strict_mask_on_tiny_cpu_model(self):
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
        from .schema_stress_model import HFSession
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        vocab = {s:i for i,s in enumerate(alphabet+['<eos>', '<unk>'])}
        backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token='<unk>'))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='<eos>', unk_token='<unk>')
        config = Qwen3Config(vocab_size=len(vocab),hidden_size=32,intermediate_size=64,
                            num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
                            eos_token_id=tokenizer.eos_token_id,max_position_embeddings=128)
        config._attn_implementation='sdpa'
        model = Qwen3ForCausalLM(config).eval()
        session = HFSession(model,tokenizer,float('inf'))
        with torch.inference_mode():
            for prefix, value in [('prefix', 7), ('prefix next', 9), ('other', 2)]:
                ids=tokenizer.encode(prefix,add_special_tokens=False)
                session.prefix(ids)
                expected=model(torch.tensor([ids]),use_cache=False,logits_to_keep=1).logits[0,-1].float()
                torch.testing.assert_close(session.logits,expected,atol=1e-6,rtol=1e-5)
                text, output, finish=session.generate(ids,32,matcher=session.matcher(dict(const=value)))
                self.assertEqual(parse_json(text),value)
                self.assertEqual(finish,'eos')
                self.assertLess(len(output),32)
        with self.assertRaises(StudyFailure):
            session.matcher(dict(oneOf=[dict(type='integer'),dict(type='number')]))

    def test_grid_is_paired_and_pilot_spans_models_tasks_and_settings(self):
        tasks = json.loads(Path('experiments/specs/20261108__benchmark_schema_stress/tasks.json').read_text())
        pilot, full = grid(tasks, 'pilot'), grid(tasks, 'full')
        self.assertEqual(len(pilot), 16)
        self.assertEqual(len(full), 48)
        self.assertEqual(len({r['attempt_id'] for r in full}), 48)
        self.assertEqual({r['task']['task_id'] for r in pilot}, {r['task_id'] for r in tasks})
        self.assertEqual({r['attempt_id'] for r in pilot} - {r['attempt_id'] for r in full}, set())

    def test_scoring_does_not_repair_values_or_accept_duplicate_keys(self):
        schema = dict(type='object', required=['x'], properties={'x':dict(type='integer')})
        self.assertEqual(score('```json\n{"x":1}\n```', schema)['status'], 'valid')
        self.assertEqual(score('{}', schema)['errors'][0]['validator'], 'required')
        self.assertFalse(score('{"x":1,"x":2}', schema)['json_syntax_ok'])
        self.assertFalse(score('{"x":NaN}', schema)['json_syntax_ok'])
        self.assertEqual(score('{"x":"\\z"}', schema)['status'], 'escape_value_error')
        with self.assertRaises(ValueError):
            parse_json('answer: {"x":1}')

    def test_format_annotation_removal_preserves_a_property_named_format(self):
        schema = dict(type='object', properties={'format':dict(type='string', format='date')})
        self.assertEqual(compiler_schema(schema)['properties']['format'], dict(type='string'))
        self.assertEqual(schema['properties']['format']['format'], 'date')

    def test_conditional_fields_are_added_without_retrying(self):
        schema = dict(type='object', properties={'kind':dict(type='string'), 'data':dict(type='integer')},
                      required=['kind'], additionalProperties=False,
                      **{'if':dict(properties={'kind':dict(const='extra')}), 'then':dict(required=['data'])})
        asked = []
        def ask(local, purpose, path, partial):
            asked.append((purpose, path))
            if purpose == 'extra_object_keys':
                return []
            return 'extra' if path == ['kind'] else 7
        result = StructureFiller(schema, ask).build()
        self.assertEqual(result, dict(kind='extra', data=7))
        self.assertEqual(score(json.dumps(result), schema)['status'], 'valid')
        self.assertEqual(len(asked), 2)

    def test_required_template_does_not_ask_for_unneeded_optional_or_arbitrary_keys(self):
        for closed in [False,True]:
            schema=dict(type='object',properties={'a':dict(const=1),'b':dict(type='string')},
                        required=['a'],additionalProperties=not closed)
            def ask(*args):
                self.fail('The required-only template needs no model decision here')
            self.assertEqual(StructureFiller(schema,ask).build(),{'a':1})

    def test_min_properties_control_respects_closed_conjuncts(self):
        schema=dict(allOf=[dict(type='object',properties={'a':dict(const=1),'b':dict(const=2)},
                                required=['a'],minProperties=2,additionalProperties=False),{}])
        def ask(local,purpose,path,partial):
            self.assertEqual(purpose,'extra_object_keys')
            self.assertEqual(local['items']['enum'],['b'])
            return ['b']
        result=StructureFiller(schema,ask).build()
        self.assertEqual(score(json.dumps(result),schema)['status'],'valid')

    def test_invalid_unconstrained_control_is_not_replaced_or_retried(self):
        seen = []
        def ask(*args):
            seen.append(args)
            return -1
        with self.assertRaises(StudyFailure) as exc:
            StructureFiller(dict(type='array', items=dict(type='string')), ask).build()
        self.assertEqual(exc.exception.status, 'filler_control_failure')
        self.assertEqual(len(seen), 1)

    def test_integer_valued_control_accepts_decimal_but_not_boolean(self):
        schema=dict(type='array',items=dict(const='x'))
        self.assertEqual(StructureFiller(schema,lambda *args:1.0).build(),['x'])
        with self.assertRaises(StudyFailure):
            StructureFiller(schema,lambda *args:True).build()

    def test_overlapping_oneof_is_not_silently_converted_to_anyof(self):
        schema = dict(oneOf=[dict(type='integer'), dict(type='number')])
        def ask(local, purpose, path, partial):
            return 0 if purpose.endswith('_branch') else 2
        result = StructureFiller(schema, ask).build()
        self.assertEqual(score(json.dumps(result), schema)['status'], 'schema_error')

    def test_allof_alternative_is_selected_once(self):
        schema=dict(allOf=[dict(oneOf=[dict(type='string'),dict(type='integer')]),dict(enum=[7,8])])
        calls=[]
        def ask(local,purpose,path,partial):
            calls.append(purpose)
            return 1 if purpose.endswith('_branch') else 7
        result=StructureFiller(schema,ask).build()
        self.assertEqual(score(json.dumps(result),schema)['status'],'valid')
        self.assertEqual(calls,['oneOf_branch','value'])

    def test_frozen_schemas_can_be_constructed_from_evaluator_witness_decisions(self):
        # Offline constructor test only. Actual runner never opens examples files.
        rows = json.loads(Path('experiments/specs/20261108__benchmark_schema_stress/tasks.json').read_text())
        for row in rows:
            with self.subTest(task=row['task_id']):
                schema = json.loads(Path(row['schema_path']).read_text())
                witness = json.loads(Path(row['examples_path']).read_text())['valid'][0]
                def ask(local, purpose, path, partial):
                    value = witness
                    for key in path:
                        value = value[key]
                    if purpose == 'extra_object_keys':
                        return []
                    if purpose == 'array_length':
                        return len(value)
                    if purpose.endswith('_branch'):
                        return 0
                    return value
                instance = StructureFiller(schema, ask).build()
                self.assertEqual(score(json.dumps(instance), schema)['status'], 'valid')


if __name__ == '__main__':
    unittest.main()
