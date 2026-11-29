import unittest
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from implementation.headroom_ablation import configure_cells
from implementation import headroom_replay as replay
from implementation.sequential_run import parser
from implementation.tests.test_headroom_replay import FakeSession, FakeTokenizer, StopRequest


class SequentialEntrypoints(unittest.TestCase):
    def cells(self):
        return [dict(phase='primary', system='ours', attempt_id='original',
                     model='test', task_id='task', seed=0)]

    def test_modes_get_distinct_identities_and_no_initial_reasoning(self):
        cells = [configure_cells(self.cells(), 'sequential-test', interface='sequential-holes-v1',
                                 mask_mode=i)[0] for i in range(3)]
        self.assertEqual(len({c['attempt_id'] for c in cells}), 3)
        self.assertEqual([c['experiment_config']['mask_mode'] for c in cells], [0, 1, 2])
        self.assertTrue(all(c['experiment_config']['reasoning_tokens'] == 0 for c in cells))
        with self.assertRaises(ValueError):
            configure_cells(self.cells(), interface='sequential-holes-v1')
        with self.assertRaises(ValueError):
            configure_cells(self.cells(), 'bad', mask_mode=0)

    def test_standalone_defaults_and_all_modes(self):
        for mode in range(3):
            args = parser().parse_args(['--schema', 's.json', '--task', 'Extract name',
                                       '--output', 'out.json', '--mask-mode', str(mode), '--compile-only'])
            self.assertEqual(args.mask_mode, mode)
        self.assertEqual(parser().parse_args(['--schema','s','--task','t','--output','o']).mask_mode, 2)

    def test_reasoning_switch_and_experiment_identity(self):
        base = ['--schema', 's', '--task', 't', '--output', 'o']
        self.assertFalse(parser().parse_args(base).reasoning)
        self.assertTrue(parser().parse_args(base + ['--reasoning']).reasoning)
        self.assertFalse(parser().parse_args(base + ['--no-reasoning']).reasoning)
        cells = self.cells() + [dict(self.cells()[0], system='unconstrained', attempt_id='baseline')]
        on = configure_cells(cells, 'reasoning-test', interface='sequential-holes-v1', reasoning=True)
        off = configure_cells(cells, 'reasoning-test', interface='sequential-holes-v1', reasoning=False)
        for a, b in zip(on, off):
            self.assertNotEqual(a['attempt_id'], b['attempt_id'])
            self.assertTrue(a['experiment_config']['reasoning_enabled'])
            self.assertIsNone(a['experiment_config']['reasoning_tokens'])
            self.assertFalse(b['experiment_config']['reasoning_enabled'])
        with self.assertRaises(ValueError):
            configure_cells(cells, reasoning=True)
        with self.assertRaises(ValueError):
            configure_cells(cells, 'bad', reasoning=True, reasoning_tokens=0)

    def test_actual_compile_only_preserves_schema_across_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schema = root/'schema.json'
            schema.write_text('{"type":"string","minLength":2}')
            results = []
            for mode in range(3):
                output = root/f'{mode}.json'
                command = [sys.executable, '-m', 'implementation.sequential_run', '--schema', str(schema),
                           '--task', 'Extract a name', '--output', str(output), '--compile-only',
                           '--mask-mode', str(mode)]
                subprocess.run(command, capture_output=True, text=True, check=True)
                result = json.loads(output.read_text())
                self.assertEqual(result['status'], 'compiled')
                self.assertEqual(result['mask_mode'], mode)
                self.assertEqual(result['compilation']['sequential_prompt_contract']['version'], 'sequential-holes-v1')
                results.append(result['compilation'])
                repeat = subprocess.run(command, capture_output=True, text=True)
                self.assertNotEqual(repeat.returncode, 0)
            self.assertTrue(all(r == results[0] for r in results))

    def test_runner_dispatch_skips_reason_and_records_conversation(self):
        cell = configure_cells(self.cells(), 'test', interface='sequential-holes-v1', mask_mode=1)[0]
        prepared = dict(case=dict(schema={'const': 1}, task='task', source=''),
                        compiled=dict(status='compiled', artifact={}), compile_seconds=0.)
        generated = dict(result=dict(status='success', value=1), trace=[], output='1',
                         messages=[dict(role='user', content='context')])
        module = SimpleNamespace(Session=FakeSession, StopRequest=StopRequest, seed_phase=lambda _: None)
        with patch('torch.cuda.reset_peak_memory_stats'), \
             patch('torch.cuda.max_memory_allocated', return_value=0), \
             patch('implementation.headroom_replay_ours.prepare_ours', return_value=prepared), \
             patch('implementation.live_comparison.HoleMasks'), \
             patch('implementation.sequential_holes.generate_sequential', return_value=generated) as run, \
             patch.object(FakeSession, 'reason', side_effect=AssertionError('Must not reason initially')):
            row = replay.run_attempt(SimpleNamespace(config=SimpleNamespace(vocab_size=100)), FakeTokenizer(), cell,
                dict(effective_schema={'const':1}, backend_schema={'const':1}), module, {}, None)
        self.assertEqual(row['status'], 'success', row)
        self.assertEqual(row['conversation'], generated['messages'])
        self.assertEqual(row['reasoning_tokens'], 0)
        self.assertEqual(run.call_args.kwargs['mask_mode'], 1)
        self.assertEqual(row['protocol'], 'sequential-holes-v1')

    def test_resident_backend_prefills_only_new_conversation_suffix(self):
        from benchmarking.grammar_headroom.structured_generation_session import Session
        session = Session.__new__(Session)
        session.ids, session.cache, session.logits = [], Mock(), None
        session.check = Mock()
        forwarded = []
        def forward(ids, kind='decode'):
            forwarded.append((list(ids), kind))
            session.ids.extend(ids)
            session.logits = object()
        session.forward = forward
        session.prefix([1, 2, 3])
        session.forward([4, 5])  # Previous assistant answer already cached.
        session.prefix([1, 2, 3, 4, 5, 6, 7])  # Next question appended.
        self.assertEqual(forwarded, [([1, 2, 3], 'prefill'), ([4, 5], 'decode'), ([6, 7], 'prefill')])
        session.cache.crop.assert_not_called()


if __name__ == '__main__':
    unittest.main()
