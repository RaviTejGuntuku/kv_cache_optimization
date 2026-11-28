import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from .continue_incomplete import continuation_seed, final_prompt, generate, originals


class Continuations(unittest.TestCase):
    def test_native_final_preserves_exact_reasoning_tokens(self):
        original = dict(model='Qwen/Qwen3-8B', calls=[dict(input_ids=[3, 4])])
        self.assertEqual(final_prompt(None, original, [5, 151668]), [3, 4, 5, 151668])

    def test_prompted_final_uses_complete_reasoning_without_eos(self):
        tokenizer = Mock()
        tokenizer.decode.return_value = 'complete reasoning'
        original = dict(model='mistralai/Mistral-7B-Instruct-v0.3', prompt='task', calls=[{}])
        final_prompt(tokenizer, original, [4, 5, 2])
        tokenizer.decode.assert_called_once_with([4, 5], skip_special_tokens=False)
        messages = tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(messages[1]['content'], 'complete reasoning')
        self.assertIn('complete reasoning', messages[2]['content'])

    def test_source_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            path = root/'raw'/'a'/'final.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(status='incomplete')))
            (root/'SHA256SUMS').write_text(hashlib.sha256(path.read_bytes()).hexdigest()+'  raw/a/final.json\n')
            self.assertEqual(len(originals(root)), 1)
            path.write_text(json.dumps(dict(status='reasoning_incomplete')))
            with self.assertRaises(ValueError):
                originals(root)

    def test_generation_runs_until_eos_and_preserves_prefix(self):
        session = Mock()
        session.eos = {2}
        session.ids = [7, 8]
        session.config = {}
        result = dict(attempt_id='a', calls=[])
        generated = []
        with tempfile.TemporaryDirectory() as root:
            with patch('benchmarking.grammar_headroom.structured_generation_session.seed_phase'), \
                 patch('benchmarking.grammar_headroom.structured_generation_session.sample', side_effect=[1, 1, 2]):
                call = generate(session, [7, 8], generated, 'final', 9, result, Path(root)/'checkpoint.json')
        session.prefix.assert_called_once_with([7, 8])
        self.assertEqual(generated, [1, 1, 2])
        self.assertEqual(call['finish_reason'], 'eos')
        self.assertEqual(session.forward.call_count, 2)

    def test_continuation_seed_is_reproducible_and_phase_specific(self):
        self.assertEqual(continuation_seed('a','final'), continuation_seed('a','final'))
        self.assertNotEqual(continuation_seed('a','final'), continuation_seed('a','reasoning'))

    def test_deadline_preserves_already_generated_tokens(self):
        from .structured_generation_session import StopRequest
        session = Mock()
        session.eos = {2}
        session.ids = [7]
        session.config = {}
        session.check.side_effect = [None, StopRequest('incomplete','request_deadline')]
        result = dict(attempt_id='a', calls=[])
        generated = []
        with tempfile.TemporaryDirectory() as root:
            with patch('benchmarking.grammar_headroom.structured_generation_session.seed_phase'), \
                 patch('benchmarking.grammar_headroom.structured_generation_session.sample', return_value=1):
                with self.assertRaises(StopRequest):
                    generate(session,[7],generated,'final',9,result,Path(root)/'checkpoint.json')
        self.assertEqual(generated,[1])
        self.assertEqual(result['calls'][0]['output_ids'],[1])

    def test_local_scoring_checks_restored_prefix_and_original_schema(self):
        from .analyze_continuations import analyze
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'source'
            path = source/'raw'/'a'/'final.json'
            path.parent.mkdir(parents=True)
            before = list(b'{"shape":')
            added = list(b'"circle"}')+[256]
            parent = dict(attempt_id='a', status='incomplete', model='test', revision='pinned',
                          task_id='shape', system='unconstrained', calls=[dict(input_ids=[3], output_ids=before)],
                          schema=dict(type='object', required=['shape'], properties=dict(shape=dict(const='circle'))),
                          effective_generation_config=dict(eos_token_id=256))
            path.write_text(json.dumps(parent))
            seal = hashlib.sha256(path.read_bytes()).hexdigest()
            (source/'SHA256SUMS').write_text(seal+'  raw/a/final.json\n')
            output = root/'result'
            artifact = output/'worker-0/raw/a/final.json'
            artifact.parent.mkdir(parents=True)
            row = dict(attempt_id='a', model='test', revision='pinned', task_id='shape', system='unconstrained',
                       original_status='incomplete',
                       source_sha256=seal, token_limit=None, timeout_seconds=300,
                       effective_generation_config=parent['effective_generation_config'],
                       calls=[dict(phase='final', input_ids=[3]+before, output_ids=added,
                                   continuation_seed=continuation_seed('a','final'))],
                       additional_reasoning_tokens=0, additional_final_tokens=len(added), elapsed_seconds=1,
                       final_started=True, stop_reason='eos', output='{"shape":"circle"}')
            artifact.write_text(json.dumps(row))
            tokenizer = Mock()
            tokenizer.decode.side_effect=lambda ids, **_: bytes(ids).decode()
            with patch('transformers.AutoTokenizer.from_pretrained', return_value=tokenizer):
                self.assertEqual(analyze(output,source,1)['outcomes'], {'valid_completion':1})
                row['calls'][0]['input_ids']=[999]
                artifact.write_text(json.dumps(row))
                with self.assertRaises(AssertionError):
                    analyze(output,source,1)


if __name__=='__main__':
    unittest.main()
