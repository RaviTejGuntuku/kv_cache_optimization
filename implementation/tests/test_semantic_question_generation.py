"""Real compiler/runtime/local masks, scripted CPU answers (not LLM accuracy)."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
from implementation.prepared_schema import PreparedSchema
from implementation.aot_masks import semantic_index_spec
from implementation.tests.test_sequential_holes import Tokenizer


class ScriptedAnswers:
    def __init__(self, tokenizer, answers):
        self.tokenizer, self.answers = tokenizer, iter(answers)
        self.ids, self.calls = [], []
        self.cache = None
        self.eos = {256}
        self.context = 1000000
        self.config = {'do_sample': False}

    def generate(self, ids, budget, *, phase, engine):
        wire = next(self.answers)
        tokens = list(wire.encode()) + [256]
        if len(tokens) > budget:
            raise AssertionError(('Answer exceeds certified allowance', len(tokens), budget))
        call = dict(input_ids=list(ids), output_ids=[], finish_reason=None, phase=phase)
        self.calls.append(call)
        for token in tokens:
            logits = torch.zeros(257)
            logits[token] = 10.
            engine.mask(logits)
            if not torch.isfinite(logits[token]):
                raise AssertionError(('Scripted valid answer token blocked', wire, len(call['output_ids']), token))
            engine.accept(token)
            call['output_ids'].append(token)
        call['finish_reason'] = 'eos'
        self.ids = list(ids) + tokens[:-1]
        return call


class SemanticGenerationTests(unittest.TestCase):
    def test_index_dfa_exact_decimal_language(self):
        for capacity in (1, 2, 10, 11, 19, 100, 101, 207):
            graph = semantic_index_spec(capacity)['byte_dfa']
            def accepts(wire):
                state = 0
                for byte in wire.encode():
                    state = graph['transitions'][state][byte]
                    if state < 0:
                        return False
                return graph['accepting'][state]
            for value in range(capacity+3):
                self.assertEqual(accepts(str(value)), value < capacity)
            for invalid in ('', '-1', '+1', '00', '01', '0.0', ' 0'):
                self.assertFalse(accepts(invalid))

    def run_case(self, schema, answers, expected, *, measure_mass=False):
        with tempfile.TemporaryDirectory() as tmp:
            vocabulary = Path(tmp)/'vocabulary.json'
            vocabulary.write_text(json.dumps(dict(vocabulary=[[i] for i in range(256)]+[[]], eos_id=256)))
            tokenizer = Tokenizer()
            handle = PreparedSchema.prepare(schema, vocabulary, tokenizer, 257,
                completion_policy=dict(max_value_bytes=64, max_items=8, max_properties=8, max_key_bytes=16),
                measure_mass=measure_mass)
            try:
                session = ScriptedAnswers(tokenizer, answers)
                result = handle.generate_semantic(session, 'Extract the supplied record. Produce JSON.',
                                                 source='SOURCE MUST REMAIN IN CONTEXT')
            finally:
                handle.close()
        self.assertTrue(result['schema_valid'], result)
        self.assertEqual(result['result']['value'], expected)
        self.assertEqual(result['retries'], 0)
        self.assertEqual(len(session.calls), len(answers))
        for call in session.calls:
            messages = call['conversation_messages']
            self.assertEqual(sum(m['content'].count('SOURCE MUST REMAIN IN CONTEXT') for m in messages), 1)
        for previous, following in zip(session.calls, session.calls[1:]):
            kept = previous['input_ids'] + previous['output_ids'][:-1]
            self.assertEqual(following['input_ids'][:len(kept)], kept)
        return result, session

    def test_optional_scalar_present_and_missing_are_atomic(self):
        schema = dict(type='object', properties={'density': {'type':'number','minimum':0}}, additionalProperties=False)
        result, _ = self.run_case(schema, ['320.0'], {'density':320})
        self.assertEqual([t['decision']['kind'] for t in result['trace']], ['OPTIONAL_VALUE'])
        self.run_case(schema, ['{"missing":true}'], {})

    def test_full_mask_mass_does_not_depend_on_narrow_integer_syntax_shadow(self):
        result, _ = self.run_case({'type':'integer','minimum':0,'maximum':5}, ['3.0'], 3,
                                  measure_mass=True)
        metrics = result['trace'][0]['mask_metrics']
        self.assertTrue(metrics['enabled'])
        self.assertEqual(metrics['steps'], 4)
        self.assertEqual(metrics['argmax_blocked_steps'], 0)
        self.assertNotIn('syntax_removed_mass_sum', metrics)
        self.assertTrue(metrics['per_step'][-1]['eos_allowed'])
        self.assertEqual(metrics['per_step'][-1]['token'], 256)

    def test_optional_null_false_zero_are_not_missing(self):
        for typ, wire, value in [('null','null',None), ('boolean','false',False), ('integer','0',0)]:
            schema = dict(type='object', properties={'fact':{'type':typ}}, additionalProperties=False)
            with self.subTest(typ=typ):
                self.run_case(schema, [wire], {'fact':value})

    def test_complete_list_no_count_and_optional_list_no_presence(self):
        items = dict(type='array',items={'type':'string','enum':['buffer','mulch','drains']},uniqueItems=True)
        schema = dict(type='object',properties={'actions':items},required=['actions'],additionalProperties=False)
        result, _ = self.run_case(schema, ['["mulch","buffer","drains"]'], {'actions':['mulch','buffer','drains']})
        self.assertEqual([t['decision']['kind'] for t in result['trace']], ['LIST_VALUE'])
        del schema['required']
        result, _ = self.run_case(schema, ['["buffer"]'], {'actions':['buffer']})
        self.assertEqual(result['trace'][0]['decision']['kind'], 'OPTIONAL_VALUE')

    def test_choice_acknowledged_without_rewriting_sampled_history(self):
        schema = dict(type='object', properties={'kind':{'enum':['air','ground']},'name':{'type':'string'}},
                      required=['kind','name'],additionalProperties=False)
        result, session = self.run_case(schema, ['0','"Ada"'], {'kind':'air','name':'Ada'})
        self.assertIn('resolved_choice', result['trace'][1]['question'])
        self.assertIn('"value":"air"', result['trace'][1]['question'])
        self.assertEqual(session.calls[1]['conversation_messages'][-2]['content'], '0')

    def test_native_constraints_still_block_duplicate_items(self):
        schema = dict(type='array',items={'enum':['red','blue']},minItems=2,maxItems=2,uniqueItems=True)
        self.run_case(schema, ['["red","blue"]'], ['red','blue'])
        with self.assertRaisesRegex(AssertionError, 'token blocked'):
            self.run_case(schema, ['["red","red"]'], ['red','red'])

    def test_complete_scalar_mapping_and_missing_key_is_data(self):
        schema = dict(type='object', additionalProperties={'type':'boolean'})
        result, _ = self.run_case(schema, ['{"missing":true,"enabled":false}'],
                                  {'missing':True,'enabled':False}, measure_mass=True)
        self.assertEqual([t['decision']['kind'] for t in result['trace']], ['MAP_VALUE'])
        self.assertIn('complete mapping', result['trace'][0]['question'])
        self.assertGreater(result['trace'][0]['mask_metrics']['steps'], 0)
        self.assertFalse(result['trace'][0]['mask_metrics']['per_step'][0]['eos_allowed'])
        self.assertTrue(result['trace'][0]['mask_metrics']['per_step'][-1]['eos_allowed'])
        with self.assertRaisesRegex(AssertionError, 'token blocked'):
            self.run_case(schema, ['{"enabled":true,"enabled":false}'], {})

    def test_optional_mapping_keeps_presence_then_extracts_all_entries(self):
        schema = dict(type='object', properties={'labels':dict(type='object',additionalProperties={'type':'string'})},
                      additionalProperties=False)
        result, _ = self.run_case(schema, ['1','{"env":"prod","team":"ops"}'],
                                  {'labels':{'env':'prod','team':'ops'}})
        self.assertEqual([t['decision']['kind'] for t in result['trace']], ['PRESENCE','MAP_VALUE'])

    def test_disjoint_branch_menus_keep_stable_indices_with_prepared_masks(self):
        item = {'type':'object', 'properties':{'route':{'enum':['A','B']}, 'value':{'type':'string'}},
                'required':['route','value'], 'additionalProperties':False,
                'if':{'properties':{'route':{'const':'A'}}},
                'then':{'properties':{'value':{'enum':['a','b']}}},
                'else':{'properties':{'value':{'enum':['c','d']}}}}
        schema = {'type':'array', 'items':item, 'minItems':2, 'maxItems':2}
        # First value menu a,b has IDs0,1; second c,d retains new IDs2,3.
        result, _ = self.run_case(schema, ['0','0','1','2'],
                                 [{'route':'A','value':'a'}, {'route':'B','value':'c'}])
        self.assertIn('"index":2,"value":"c"', result['trace'][-1]['question'])


if __name__ == '__main__':
    unittest.main()
