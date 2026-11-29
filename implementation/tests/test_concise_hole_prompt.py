import copy
import json
from decimal import Decimal
import unittest

from implementation.concise_hole_prompt import (
    PromptContextLimit, WITNESS_STEM, committed_values, render, render_with_stats,
    schema_summary,
)


def packet():
    return dict(breakpoint='CHOICE', target='/item', task='Select the requested item.',
                source='The requester selected TVSHOW.', committed={},
                schema_constraints={'local': {'type': 'object'}, 'document': {}},
                generation_limits={'remaining_value_bytes': 32768},
                response_codec='index', options=[{'value': 'MOVIE'}, {'value': 'TVSHOW'}])


class ConciseHolePromptTests(unittest.TestCase):
    def test_value_options_preserve_order_unicode_and_full_contents(self):
        p = packet()
        p['options'] = [{'value': 'B' * 10000}, {'value': 'é😀'}, {'value': Decimal('0.00000000000000001')}]
        text, stats = render_with_stats(p)
        self.assertIn('0: {"value":"' + 'B' * 10000 + '"}', text)
        self.assertIn('1: {"value":"é😀"}', text)
        self.assertIn('2: {"value":1E-17}', text)
        self.assertEqual(stats['option_count'], 3)
        self.assertFalse(stats['truncated'])

    def test_schema_choices_do_not_invent_controller_mapping(self):
        p = packet()
        base = {'type': 'object', 'properties': {'type': {'enum': ['MOVIE', 'TVSHOW']}},
                'allOf': [{'if': {'properties': {'type': {'const': 'MOVIE'}}},
                           'then': {'properties': {'data': {'required': ['title']}}}}]}
        p['options'] = [{'value': {'schema_json': json.dumps({'allOf': [base,
            {'properties': {'data': {'type': 'object', 'required': ['title', 'index']}}}]})}}]
        text = render(p)
        self.assertNotIn('schema_json', text)
        self.assertNotIn('"const":"MOVIE"', text)
        self.assertIn('"required":["title","index"]', text)
        self.assertIn('conditional_rules_enforced_by_engine', text)
        self.assertIn('"enum":["MOVIE","TVSHOW"]', text)

    def test_actual_literal_metadata_like_object_is_not_interpreted(self):
        p = packet()
        p['hole_role'] = 'literal_choice'
        p['options'] = [{'value': {'schema_json': 'actual user data', 'dfa': [1, 2]}}]
        self.assertIn('actual user data', render(p))
        self.assertIn('"dfa":[1,2]', render(p))

    def test_committed_dedup_is_exact_and_escaped_pointer_aware(self):
        values = {'/a': {'serialized_json': '{"x/y":[{"n":2}],"note":"keep me"}'},
                  '/a/x~1y/0/n': {'serialized_json': '2'}, '/a/x~1y/@count': 1,
                  '/a/x~1y/0': {'serialized_json': '{"n":2}'},
                  '/a/n': {'serialized_json': '3'},
                  '/a/@schema': {'schema_json': 'MUST NOT APPEAR'}}
        result = committed_values(values)
        self.assertEqual(set(result), {'/a', '/a/n'})
        self.assertEqual(result['/a']['note'], 'keep me')
        self.assertEqual(result['/a/n'], 3)

    def test_conflicting_descendant_not_dropped(self):
        self.assertEqual(set(committed_values({'/a': {'x': 1}, '/a/x': 2})), {'/a', '/a/x'})

    def test_schema_summary_keeps_conjunctions_not_fake_merge(self):
        summary = schema_summary({'allOf': [{'enum': [1, 2]}, {'enum': [2, 3]}]})
        self.assertEqual(summary, {'all_required': [{'enum': [1, 2]}, {'enum': [2, 3]}]})

    def test_task_source_and_reasoning_policies(self):
        p = packet()
        p['task'] = 'task_' * 10000
        p['source'] = 'source_' * 10000
        text, stats = render_with_stats(p, {'text': 'THOUGHT'}, reasoning_policy='omit')
        self.assertIn(p['task'], text)
        self.assertIn(p['source'], text)
        self.assertNotIn('THOUGHT', text)
        self.assertEqual(stats['reasoning_policy'], 'omit')
        self.assertIn('THOUGHT', render(p, {'text': 'THOUGHT'}, reasoning_policy='full'))

    def test_only_exact_generated_witness_schema_can_be_projected(self):
        p = packet()
        p['schema_constraints']['document'] = {'type': 'object', 'required': ['x']}
        p['task'] = WITNESS_STEM + '\nSchema: ' + json.dumps(p['schema_constraints']['document'])
        _, stats = render_with_stats(p, task_schema_policy='project_exact_witness')
        self.assertTrue(stats['task_schema_projected'])
        p['task'] = p['task'].replace('\nSchema: ', '\nSchema:\n')
        self.assertTrue(render_with_stats(p, task_schema_policy='project_exact_witness')[1]['task_schema_projected'])
        self.assertIn(p['task'], render(p))
        p['task'] += '\nAlso make x reflect the document source.'
        text, stats = render_with_stats(p, task_schema_policy='project_exact_witness')
        self.assertFalse(stats['task_schema_projected'])
        self.assertIn(p['task'], text)

    def test_context_failure_reports_without_truncation(self):
        p = packet()
        with self.assertRaises(PromptContextLimit) as raised:
            render(p, token_counter=len, max_prompt_tokens=5)
        self.assertGreater(raised.exception.stats['prompt_tokens'], 5)
        self.assertFalse(raised.exception.stats['truncated'])
        with self.assertRaises(ValueError):
            render(p, max_prompt_tokens=5)

    def test_deterministic_nonmutating_and_stats(self):
        p = packet()
        before = copy.deepcopy(p)
        a = render_with_stats(p)
        b = render_with_stats(p)
        self.assertEqual(a, b)
        self.assertEqual(p, before)
        self.assertEqual(a[1]['prompt_characters'], len(a[0]))
        self.assertEqual(a[1]['prompt_bytes'], len(a[0].encode()))

    def test_failure_instructions_follow_backend_capability(self):
        p = packet()
        p['failure_slots'] = [0, 1]
        p['evidence_policy'] = 'Report a failure if unsupported.'
        p['domain_restrictions'] = [{'instruction': 'Choose a distinct JSON value. If the source requires a duplicate, report !FAIL SOURCE_SCHEMA_CONFLICT.'}]
        text, stats = render_with_stats(p, allow_failure_frames=False)
        self.assertNotIn('!FAIL', text)
        self.assertNotIn('Failure slots:', text)
        self.assertNotIn('failure frame', text)
        self.assertNotIn('Report a failure', text)
        self.assertIn('Choose a distinct JSON value.', text)
        self.assertIn('Return only the answer;', text)
        self.assertFalse(stats['allow_failure_frames'])
        text, stats = render_with_stats(p)
        self.assertIn('!FAIL CODE', text)
        self.assertIn('Failure slots:', text)
        self.assertTrue(stats['allow_failure_frames'])

    def test_all_breakpoint_codecs_and_domain_options(self):
        for kind, codec in [('CHOICE', 'index'), ('PRESENCE', 'presence_index'),
                            ('VALUE', 'json_value'), ('COUNT', 'count'),
                            ('LIST', 'json_list'), ('GROUP', 'tuple'),
                            ('CHECK_EVIDENCE', 'confirmation')]:
            with self.subTest(kind=kind):
                p = packet()
                p.update(breakpoint=kind, response_codec=codec, targets=['/a', '/b'])
                p['domain_restrictions'] = [{'matching_schema': {'type': 'string', 'enum': ['a', 'b']},
                                            'excluded_json_wires': ['"a"'], 'min_count': 1, 'max_count': 3}]
                text = render(p)
                self.assertIn('"excluded_json_wires":["\\"a\\""]', text)
                self.assertIn('"min_count":1', text)


if __name__ == '__main__':
    unittest.main()
