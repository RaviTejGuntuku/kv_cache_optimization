"""Saved model-call inspection must not reconstruct prompts or omit failed calls."""
import json
from pathlib import Path
import tempfile
import unittest

from benchmarking.grammar_headroom.serve_followup import replay_model_calls


class HeadroomPromptInspection(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'attempts').mkdir()
        self.identity = '0123456789abcdef01234567'
        reasoning = dict(phase='reasoning', input_ids=[1, 2], input_text='  <user>Exact schema\n',
                         output_ids=[3], text='Reasoning\n', finish_reason='reasoning_complete')
        hole = dict(phase='final', input_ids=[4, 5, 6], input_text='Question: choose\n0: A\n1: B',
                    output_ids=[7, 8], text='1<EOS>', finish_reason='eos')
        failed = dict(phase='final', input_ids=list(range(193000)),
                      input_text='oversized saved prompt\n' * 1000, output_ids=[], finish_reason=None)
        self.record = dict(attempt_id=self.identity, task_id='stress', system='ours', model='model',
                           status='context_limit', stop_reason='input exceeds context',
                           calls=[reasoning, hole, failed], trace=[dict(call=hole,
                           packet=dict(target='/shipping/method', breakpoint='ENUM', decision_id='d1'),
                           prompt='Question: choose\n0: A\n1: B', wire='1', mask_kind='enum')])
        self.save()

    def save(self):
        (self.root / 'attempts' / (self.identity + '.json')).write_text(json.dumps(self.record))

    def test_pagination_has_only_small_metadata_and_includes_failed_call(self):
        first = replay_model_calls(self.root, self.identity, limit=2)
        self.assertEqual(first['total'], 3)
        self.assertEqual(first['next_offset'], 2)
        self.assertEqual(first['calls'][0]['label'], 'Initial reasoning')
        self.assertEqual(first['calls'][1]['target'], '/shipping/method')
        last = replay_model_calls(self.root, self.identity, offset=2, limit=2)
        self.assertIsNone(last['next_offset'])
        self.assertEqual(last['calls'][0]['input_tokens'], 193000)
        self.assertEqual(last['calls'][0]['output_tokens'], 0)
        self.assertIsNone(last['calls'][0]['finish_reason'])
        self.assertFalse(last['calls'][0]['trace_available'])
        self.assertLess(len(json.dumps(last)), 3000)
        self.assertNotIn('input_text', last['calls'][0])

    def test_exact_input_output_and_token_ids_preserved(self):
        for index in range(3):
            result = replay_model_calls(self.root, self.identity, index=index)
            self.assertEqual(result['call'], self.record['calls'][index])
        failed = replay_model_calls(self.root, self.identity, index=2)
        self.assertEqual(failed['attempt_status'], 'context_limit')
        self.assertIsNone(failed['hole_trace'])
        hole = replay_model_calls(self.root, self.identity, index=1)
        self.assertEqual(hole['hole_trace']['wire'], '1')

    def test_missing_text_and_trace_are_not_reconstructed(self):
        self.record['trace'] = []
        del self.record['calls'][1]['input_text']
        self.record['prompt'] = 'Do not silently substitute document prompt'
        self.save()
        result = replay_model_calls(self.root, self.identity, index=1)
        self.assertNotIn('input_text', result['call'])
        self.assertFalse(result['metadata']['input_text_recorded'])
        self.assertIsNone(result['metadata']['target'])

    def test_no_calls_and_non_ours_final_label(self):
        self.record['system'] = 'xgrammar'
        self.save()
        self.assertEqual(replay_model_calls(self.root, self.identity, index=1)['metadata']['label'], 'Document generation')
        self.record['calls'] = []
        self.save()
        self.assertEqual(replay_model_calls(self.root, self.identity)['calls'], [])

    def test_identity_and_page_validation(self):
        for identity in ['../secret', self.identity + '/other', 'bad']:
            with self.assertRaises(ValueError):
                replay_model_calls(self.root, identity)
        for args in [dict(offset=-1), dict(limit=0), dict(limit=51), dict(index=-1)]:
            with self.assertRaises(ValueError):
                replay_model_calls(self.root, self.identity, **args)
        with self.assertRaises(IndexError):
            replay_model_calls(self.root, self.identity, index=3)

    def test_saved_hole_metadata_survives_missing_trace_and_failed_context(self):
        stats = dict(version='concise-v1', prompt_characters=120, section_characters={'Task': 40, 'Options': 60},
                     chat_template_input_tokens=193000, option_value_sha256=['large-detail-only'] * 1000)
        self.record['calls'][2]['hole'] = dict(target='/failed/value', kind='VALUE', index=2, prompt_stats=stats)
        self.record['prompt_interface'] = 'concise'
        self.save()
        result = replay_model_calls(self.root, self.identity, index=2)
        self.assertEqual(result['metadata']['target'], '/failed/value')
        self.assertEqual(result['metadata']['target_source'], 'saved call.hole')
        self.assertEqual(result['metadata']['breakpoint'], 'VALUE')
        self.assertEqual(result['metadata']['hole_index'], 2)
        self.assertEqual(result['metadata']['prompt_stats']['section_characters'], stats['section_characters'])
        self.assertNotIn('option_value_sha256', result['metadata']['prompt_stats'])
        self.assertEqual(result['call']['hole']['prompt_stats'], stats)
        self.assertEqual(result['prompt_interface'], 'concise')
        self.assertFalse(result['metadata']['trace_available'])

    def test_trace_stats_fallback_and_frozen_missing_metadata(self):
        self.record['trace'][0]['prompt_stats'] = dict(version='saved-trace-v1', prompt_characters=42)
        self.save()
        result = replay_model_calls(self.root, self.identity, index=1)
        self.assertEqual(result['metadata']['prompt_stats']['version'], 'saved-trace-v1')
        self.assertEqual(result['metadata']['target_source'], 'saved trace.packet')
        frozen = replay_model_calls(self.root, self.identity, index=0)
        self.assertEqual(frozen['metadata']['prompt_stats'], {})
        self.assertIsNone(frozen['metadata']['target_source'])


class ConciseContextComparison(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.original_root = self.root / '20261127_headroom44_replay'
        self.new_root = self.root / '20261127_concise_context_rerun'
        for directory in [self.original_root, self.new_root]:
            (directory / 'attempts').mkdir(parents=True)
        self.original_id = 'a' * 24
        self.new_id = 'b' * 24
        self.original = dict(attempt_id=self.original_id, task_id='stress', model='model', revision='rev',
            system='ours', schema_sha256='schema', status='context_limit', schema_valid=None,
            output='', partial_output='partial old', timings={'T_request': 10}, calls=[])
        self.current = dict(self.original, attempt_id=self.new_id, primary_attempt_id=self.original_id,
            status='success', schema_valid=True, output='{"answer":1}', partial_output='',
            prompt_interface='concise-v1', timings={'T_request': 5})
        (self.original_root / 'attempts' / (self.original_id + '.json')).write_text(json.dumps(self.original))
        self.manifest = dict(cases=[dict(original_attempt_id=self.original_id, attempt_id=self.new_id)])
        (self.new_root / 'selection-manifest.json').write_text(json.dumps(self.manifest))

    def test_pending_is_not_success_or_failure_and_original_output_is_lazy(self):
        from benchmarking.grammar_headroom.serve_followup import concise_context_comparison
        result = concise_context_comparison(self.root)
        self.assertEqual(result['finalized'], 0)
        self.assertIsNone(result['cases'][0]['current'])
        self.assertNotIn('output', result['cases'][0]['original'])
        self.assertIn('not a pure prompt-only', result['scope'])

    def test_separate_pair_preserves_saved_outputs_and_calls_cohort(self):
        from benchmarking.grammar_headroom.serve_followup import concise_context_comparison
        (self.new_root / 'attempts' / (self.new_id + '.json')).write_text(json.dumps(self.current))
        result = concise_context_comparison(self.root, self.original_id)
        pair = result['cases'][0]
        self.assertEqual(result['finalized'], 1)
        self.assertEqual(pair['original']['partial_output'], 'partial old')
        self.assertEqual(pair['current']['output'], '{"answer":1}')
        self.assertEqual(pair['original']['calls_cohort'], 'primary')
        self.assertEqual(pair['current']['calls_cohort'], 'concise-context')
        self.assertNotIn('expected_rows', result)

    def test_reject_mismatched_original_reference_or_schema(self):
        from benchmarking.grammar_headroom.serve_followup import concise_context_comparison
        path = self.new_root / 'attempts' / (self.new_id + '.json')
        for key, value in [('primary_attempt_id', 'c'*24), ('schema_sha256', 'wrong')]:
            wrong = dict(self.current, **{key:value})
            path.write_text(json.dumps(wrong))
            with self.assertRaises(ValueError):
                concise_context_comparison(self.root)
        with self.assertRaises(ValueError):
            concise_context_comparison(self.root, '../secret')

    def test_absent_cohort_hidden(self):
        from benchmarking.grammar_headroom.serve_followup import concise_context_comparison
        (self.new_root / 'selection-manifest.json').unlink()
        self.assertFalse(concise_context_comparison(self.root)['available'])

    def test_selected_original_hash_is_verified(self):
        from benchmarking.grammar_headroom.serve_followup import concise_context_comparison
        self.manifest['cases'][0]['original_sha256'] = 'wrong'
        (self.new_root / 'selection-manifest.json').write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, 'artifact hash mismatch'):
            concise_context_comparison(self.root)
