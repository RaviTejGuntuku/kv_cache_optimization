import copy
import unittest
from decimal import Decimal

from implementation.sequential_prompt import initial_context, render_hole, _WITNESS_STEM


def packet(kind='VALUE', schema=None, codec='json_value'):
    return dict(breakpoint=kind, target='/recipient/name', response_codec=codec,
                schema_constraints={'local': schema or {'type': 'string'}, 'document': {}},
                task='DO NOT REPEAT TASK', source='DO NOT REPEAT SOURCE',
                committed={'x': 'DO NOT REPEAT HISTORY'}, generation_limits={})


class SequentialPromptTests(unittest.TestCase):
    def test_initial_schema_once_and_exact_witness_rewrite(self):
        case = dict(schema={'type': 'string'}, task=_WITNESS_STEM + '\nSchema: {"type":"string"}', source='')
        text = initial_context(case)
        self.assertEqual(text.count('"type"'), 1)
        self.assertNotIn('Reason about its requirements', text)
        self.assertIn('Do not generate the complete document', text)
        case['task'] += '\nAn extra instruction.'
        self.assertIn(case['task'], initial_context(case))

    def test_structured_context_is_preserved(self):
        text = initial_context({'task': {'request': 'extract'}, 'source': {'name': 'Ada'}, 'schema': {}})
        self.assertIn('Task: {"request":"extract"}', text)
        self.assertIn('Source: {"name":"Ada"}', text)

    def test_runtime_numeric_and_canonical_descriptors_are_constraints(self):
        for descriptor in ('Numeric constraints: ', 'Canonical item constraints: '):
            p = packet(schema={'type': 'number', 'maximum': 100})
            p['runtime_decision'] = {'schema_constraints': {'type': 'number',
                'description': descriptor + '{"minimum":2,"multipleOf":0.5}'}}
            text = render_hole(p)
            self.assertIn('"minimum":2', text)
            self.assertIn('"multipleOf":0.5', text)
            self.assertIn('"maximum":100', text)
            self.assertNotIn(descriptor, text)
            p['schema_constraints']['local'] = p['runtime_decision']['schema_constraints']
            p['description'] = p['runtime_decision']['schema_constraints']['description']
            self.assertNotIn(descriptor, render_hole(p))

    def test_context_and_history_not_in_hole(self):
        text = render_hole(packet())
        self.assertNotIn('DO NOT REPEAT', text)
        self.assertNotIn('Reference JSON Schema', text)
        self.assertIn('Exactly one JSON string.', text)

    def test_typed_value_and_description(self):
        p = packet(schema={'type': 'integer', 'minimum': Decimal('0.1'), 'multipleOf': Decimal('0.01')})
        p['description'] = 'Quoted "description"\nnext'
        text = render_hole(p)
        self.assertIn('"multipleOf":0.01', text)
        self.assertIn('integer value', text)
        self.assertIn('Description: "Quoted', text)
        self.assertNotIn('\nnext', text)

    def test_options_preserve_values_and_branches(self):
        p = packet('CHOICE', codec='index')
        p['options'] = [{'value': 'air'}, {'value': {'schema_json': '{"properties":{"x":{"const":3}}}'}}]
        text = render_hole(p)
        self.assertIn('0: "air"', text)
        self.assertIn('"const":3', text)
        self.assertNotIn('schema_json', text)
        p['hole_role'] = 'literal_choice'
        self.assertIn('schema_json', render_hole(p))

    def test_presence_count_list_and_key(self):
        p = packet('PRESENCE', codec='presence_index')
        p['options'] = [{'value': False}, {'value': True}]
        self.assertIn('Should /recipient/name be included?', render_hole(p))
        p = packet('COUNT', codec='count')
        p['domain_restrictions'] = [{'min_count': 1, 'max_count': 3}]
        self.assertIn('"max_count":3', render_hole(p))
        self.assertIn('not an option index', render_hole(p))
        p = packet(schema={'type': 'array', 'items': {'type': 'string'}, 'uniqueItems': True})
        self.assertIn('Provide the list', render_hole(p))
        self.assertIn('"uniqueItems":true', render_hole(p))
        p = packet()
        p['hole_role'] = 'additional_field_key'
        self.assertIn('next property name', render_hole(p))

    def test_no_old_failure_or_arbitrary_instruction_prose(self):
        p = packet()
        p['domain_restrictions'] = [{'instruction': 'Output !FAIL or rewrite all JSON', 'blocked_keys': ['id']}]
        text = render_hole(p)
        self.assertNotIn('!FAIL', text)
        self.assertIn('"blocked_keys":["id"]', text)

    def test_root_pattern_and_exact_constraints(self):
        p = packet(schema={'type': 'string', 'pattern': '[a-z]', 'maxLength': 10})
        p['target'] = ''
        text = render_hole(p)
        self.assertIn('the document root', text)
        self.assertIn('search semantics', text)
        self.assertIn('"maxLength":10', text)

    def test_raw_decision_restores_effective_domain_and_matching_context(self):
        p = packet('COUNT', codec='count')
        p['hole_role'] = 'contains_count'
        p['domain_restrictions'] = [{'min_count': 1, 'max_count': 2}]
        p['runtime_decision'] = {'matching_schema': {'const': 'red'}, 'total_items': 3}
        text = render_hole(p)
        self.assertIn('satisfy the matching condition', text)
        self.assertIn('\"matching_schema\"', text)
        self.assertIn('\"total_items\":3', text)
        p = packet()
        p['runtime_decision'] = {'schema_constraints': {'type': 'number', 'minimum': 2}}
        self.assertIn('Exactly one JSON number.', render_hole(p))

    def test_nonmutation_and_rejection(self):
        p = packet()
        old = copy.deepcopy(p)
        self.assertEqual(render_hole(p), render_hole(p))
        self.assertEqual(p, old)
        for key, value in [('breakpoint', 'UNKNOWN'), ('response_codec', 'UNKNOWN')]:
            bad = dict(p, **{key: value})
            with self.assertRaises(ValueError): render_hole(bad)
        p['schema_constraints']['local'] = False
        with self.assertRaises(ValueError): render_hole(p)


class PinnedQwenSequentialPrefixTests(unittest.TestCase):
    """Optional CPU-only real-template regression; never downloads in tests."""
    @classmethod
    def setUpClass(cls):
        try:
            from transformers import AutoTokenizer
            cls.tokenizer = AutoTokenizer.from_pretrained(
                'Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218',
                local_files_only=True)
        except (ImportError, OSError) as error:
            raise unittest.SkipTest('Pinned tokenizer is not locally available: ' + str(error))

    def test_real_qwen_suffix_preserves_all_cached_tokens(self):
        from implementation.sequential_holes import append_prompt_ids, common_prefix_length
        tokenizer = self.tokenizer
        for answer in ('"Ada Chen"', '"é😀漢字"', '"' + 'text ' * 100 + '"'):
            messages = [{'role': 'user', 'content': 'Question: Provide /recipient. Answer one JSON string.'}]
            initial = append_prompt_ids(tokenizer, messages)
            cached = initial + tokenizer.encode(answer, add_special_tokens=False)
            messages += [{'role': 'assistant', 'content': answer},
                         {'role': 'user', 'content': 'Question: Provide /city. Answer one JSON string.'}]
            rerendered = tokenizer.apply_chat_template(messages, tokenize=True,
                add_generation_prompt=True, enable_thinking=False, date_string='09 Nov 2026')
            actual = append_prompt_ids(tokenizer, messages, cached)
            self.assertLess(common_prefix_length(cached, rerendered), len(cached))
            self.assertEqual(actual[:len(cached)], cached)
            suffix = tokenizer.decode(actual[len(cached):])
            self.assertTrue(suffix.startswith('<|im_end|>\n<|im_start|>user\n'))
            self.assertTrue(suffix.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'))
            self.assertEqual(tokenizer.decode(actual).count(answer), 1)
            cached = actual + tokenizer.encode('"Boston"', add_special_tokens=False)
            messages += [{'role': 'assistant', 'content': '"Boston"'},
                         {'role': 'user', 'content': 'Question: Provide /country. Answer one JSON string.'}]
            third = append_prompt_ids(tokenizer, messages, cached)
            self.assertEqual(third[:len(cached)], cached)
            self.assertEqual(tokenizer.decode(third).count('"Boston"'), 1)


if __name__ == '__main__':
    unittest.main()
