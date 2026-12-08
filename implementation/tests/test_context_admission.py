"""Admission precedes native generation; hostile CPU answers exercise its bound."""
import json
from pathlib import Path
import re
import tempfile
import unittest

import torch

from implementation.context_admission import (ByteChatTokenizer, ContextAdmission,
    ContextAdmissionError, EncodingProfile)
from implementation.prepared_schema import PreparedSchema
from implementation.tests.test_semantic_question_generation import ScriptedAnswers


class ResistantAnswers(ScriptedAnswers):
    """Select the long branch, then resist EOS and closing each string."""
    def __init__(self, tokenizer):
        super().__init__(tokenizer, [])

    def generate(self, ids, budget, *, phase, engine):
        text = self.tokenizer.decode(ids)
        options = re.findall(r'(\d+): "long"', text)
        scripted = list(options[-1].encode()) if options and 'Choose the source-supported option' in text.split('Field:')[-1] else []
        call = dict(input_ids=list(ids), output_ids=[], finish_reason=None, phase=phase)
        self.calls.append(call)
        for step in range(budget):
            logits = torch.zeros(257)
            logits[256] = -1000  # EOS is selected only when everything else is blocked.
            for token, score in ((ord('a'),100), (ord('1'),90), (ord('0'),80), (ord('"'),70)):
                logits[token] = score
            if scripted and step < len(scripted):
                logits[scripted[step]] = 10000
            engine.mask(logits)
            token = int(logits.argmax())
            self.assert_budget(ids, call, budget)
            engine.accept(token)
            call['output_ids'].append(token)
            if token == 256:
                call['finish_reason'] = 'eos'
                break
        if call['finish_reason'] != 'eos':
            raise AssertionError('Adversary exhausted certified answer allowance')
        self.ids = list(ids) + call['output_ids'][:-1]
        return call

    def assert_budget(self, ids, call, budget):
        if len(ids) + len(call['output_ids']) + 1 >= self.context:
            raise AssertionError('Adversary reached context window')


def nested(depth):
    if not depth:
        return {'type':'string'}
    return dict(type='object', properties={'mode':{'enum':['short','long']}, 'next':nested(depth-1)},
                required=['mode'], additionalProperties=False,
                **{'if':{'properties':{'mode':{'const':'long'}}},
                   'then':{'required':['next']}, 'else':{'properties':{'next':False}}})


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.vocab = Path(self.tmp.name)/'vocab.json'
        self.vocab.write_text(json.dumps(dict(vocabulary=[[i] for i in range(256)]+[[]], eos_id=256)))
        self.tokenizer = ByteChatTokenizer()

    def prepare(self, schema):
        handle = PreparedSchema.prepare(schema,self.vocab,self.tokenizer,257,measure_mass=False,
            completion_policy=dict(max_value_bytes=12,max_items=3,max_properties=3,max_key_bytes=8))
        self.addCleanup(handle.close)
        return handle

    def test_nested_branches_adversary_and_exact_rejection_boundary(self):
        handle = self.prepare(nested(4))
        certificate = handle.preflight_context('Extract the long chain.', context_limit=100000)
        needed = certificate['required_context_tokens']
        with self.assertRaises(ContextAdmissionError) as error:
            handle.preflight_context('Extract the long chain.', context_limit=needed)
        self.assertEqual(error.exception.certificate['rejection_scope'], 'execution_configuration')
        session = ResistantAnswers(self.tokenizer)
        session.context = needed+1
        result = handle.generate_semantic(session,'Extract the long chain.',context_mode='sequential')
        self.assertTrue(result['schema_valid'])
        self.assertEqual(len(session.calls), 5)
        for row in result['trace']:
            self.assertLess(row['input_tokens']+row['hole_token_allowance'], session.context)
        self.assertEqual(result['retries'],0)
        self.assertEqual(result['context_certificate']['required_context_tokens'], needed)

    def test_admission_rejects_before_model_or_native_session(self):
        from unittest.mock import patch
        handle = self.prepare(nested(2))
        session = ScriptedAnswers(self.tokenizer, [])
        session.context = 100
        with patch('implementation.semantic_question_generation.RuntimeSession') as native:
            with self.assertRaises(ContextAdmissionError):
                handle.generate_semantic(session,'Extract values.',context_mode='sequential')
            native.assert_not_called()
        self.assertEqual(session.calls,[])

    def test_independent_mode_preserves_source_without_prior_answers(self):
        handle = self.prepare(dict(type='object',properties={k:dict(type='string') for k in ('a','b','c')},
                                   required=['a','b','c'],additionalProperties=False))
        task, source = 'Extract the fields.', 'SOURCE: a=one, b=two, c=three'
        sequential = handle.preflight_context(task,source,context_limit=100000)
        independent = handle.preflight_context(task,source,context_limit=100000,mode='independent')
        self.assertLess(independent['required_context_tokens'],sequential['required_context_tokens'])
        session = ScriptedAnswers(self.tokenizer,['"one"','"two"','"three"'])
        session.context = independent['required_context_tokens']+1
        result = handle.generate_semantic(session,task,source,context_mode='independent')
        self.assertTrue(result['schema_valid'])
        for call in session.calls:
            self.assertIn(source,self.tokenizer.decode(call['input_ids']))
            self.assertEqual(sum(m['role']=='assistant' for m in call['conversation_messages']),0)
        self.assertNotIn('"one"',self.tokenizer.decode(session.calls[-1]['input_ids']))

    def test_shallow_wide_work_exceeds_a_deeper_small_branch(self):
        deep = self.prepare(nested(2))
        wide = self.prepare(dict(type='object',properties={str(i):dict(type='string') for i in range(10)},
                                required=[str(i) for i in range(10)],additionalProperties=False))
        dc = deep.preflight_context('Extract.',context_limit=100000)
        wc = wide.preflight_context('Extract.',context_limit=100000)
        self.assertGreater(wc['maximum_path_tokens'],dc['maximum_path_tokens'])

    def test_grouped_lists_and_maps_match_runtime_reservation(self):
        for schema, answer in [
            (dict(type='array',items=dict(type='string'),maxItems=3),['["a","b"]']),
            (dict(type='object',additionalProperties=dict(type='integer')),['1','"a"','1','0'])]:
            with self.subTest(schema=schema):
                handle = self.prepare(schema)
                c = handle.preflight_context('Extract.',context_limit=100000)
                self.assertEqual(c['maximum_holes'],1 if schema['type']=='array' else 10)
                session = ScriptedAnswers(self.tokenizer,answer)
                session.context = c['required_context_tokens']+1
                result = handle.generate_semantic(session,'Extract.',context_mode='sequential')
                self.assertTrue(result['schema_valid'])

    def test_independent_object_progress_is_explicit_and_bounded(self):
        schema = dict(type='object',properties={'fixed':{'const':'F'}},required=['fixed'],
            additionalProperties=dict(type='object',properties={'x':{'type':'string'}},
                                      required=['x'],additionalProperties=False))
        handle = self.prepare(schema)
        certificate = handle.preflight_context('Extract the record.',context_limit=100000,mode='independent')
        session = ScriptedAnswers(self.tokenizer,['1','"extra"','"v"','0'])
        session.context = certificate['required_context_tokens']+1
        result = handle.generate_semantic(session,'Extract the record.',context_mode='independent')
        self.assertTrue(result['schema_valid'])
        self.assertIn('Handled/reserved field names: ["fixed","extra"]',result['trace'][-1]['question'])
        self.assertEqual(result['result']['value'],{'fixed':'F','extra':{'x':'v'}})

    def test_unknown_tokenizer_and_template_bundle_not_silently_certified(self):
        with self.assertRaisesRegex(ValueError,'TOKENIZER_PROFILE_UNSUPPORTED'):
            EncodingProfile(object())
        handle = self.prepare({'type':'string'})
        with self.assertRaisesRegex(ValueError,'TEMPLATE_BUNDLE_UNSUPPORTED'):
            handle.generate_semantic(ScriptedAnswers(self.tokenizer,[]),'Extract.',context_mode='sequential',template_bundle={})

    def test_zero_holes_requires_no_context(self):
        handle = self.prepare({'const':{'fixed':'value'}})
        self.assertEqual(handle.preflight_context('Unused.',context_limit=1)['required_context_tokens'],0)

    def test_impossible_pattern_never_gets_an_admitted_handle(self):
        with self.assertRaises(ValueError):
            self.prepare({'type':'string','pattern':'^a$','minLength':2})

    def test_execution_rejection_has_its_own_result_category(self):
        from implementation.experiment1_gpu import classify_exception
        error = ContextAdmissionError(dict(required_context_tokens=100,context_limit=100))
        self.assertEqual(classify_exception(error),'execution_configuration_rejection')

    def test_enum_metadata_looking_keys_are_user_data(self):
        handle = self.prepare({'enum':[{'serialized_json':'not JSON'},{'serialized_json':'also not JSON'}]})
        session = ScriptedAnswers(self.tokenizer,['0'])
        result = handle.generate_semantic(session,'Select the first object.',context_mode='independent')
        self.assertTrue(result['schema_valid'])
        self.assertEqual(result['result']['value'],{'serialized_json':'not JSON'})


class CachedModelProfiles(unittest.TestCase):
    def test_four_cached_tokenizers_and_chat_framing(self):
        from transformers import AutoTokenizer
        from implementation.prompt_model_catalog import PINS
        models = ('Qwen/Qwen3-8B','Qwen/Qwen3-14B','mistralai/Mistral-7B-Instruct-v0.3',
                  'mistralai/Mistral-Nemo-Instruct-2407')
        artifact = dict(plan=dict(op='string',min_bytes=2,completion_max_bytes=8))
        case = dict(schema={'type':'string'},task='Extract.',source='UNIQUE SOURCE TEXT')
        tested = 0
        for model in models:
            try:
                tokenizer = AutoTokenizer.from_pretrained(model,revision=PINS[model],local_files_only=True)
            except OSError:
                continue
            tested += 1
            with self.subTest(model=model):
                profile = EncodingProfile(tokenizer)
                for text in ('a b\nc', '\u0390'*30, 'a\u0301'*30, '𐀀🙂é', '<|im_end|> [INST] ▁'):
                    self.assertLessEqual(len(tokenizer.encode(text,add_special_tokens=False)),profile.bound(len(text.encode())))
                admission = ContextAdmission(artifact,0,case,tokenizer,100000,model_id=model)
                first = admission.prompt_ids('Field: /a',None)
                first_answer = first + tokenizer.encode('"done"',add_special_tokens=False)
                second = admission.prompt_ids('Field: /b',first_answer)
                self.assertEqual(second[:len(first_answer)], first_answer)
                self.assertEqual(tokenizer.decode(second).count('UNIQUE SOURCE TEXT'),1)
                admission.check_call(first,9)
        if not tested:
            self.skipTest('Pinned model tokenizers are not cached; no downloads performed')


if __name__ == '__main__':
    unittest.main()
