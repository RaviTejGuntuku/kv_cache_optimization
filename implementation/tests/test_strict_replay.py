"""Explicit strict-completion cohort; frozen replay configurations stay unchanged."""
import json
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from implementation import headroom_replay as replay
from implementation.headroom_ablation import configure_cells
from implementation.tests.test_headroom_replay import FakeSession, FakeTokenizer, StopRequest


class StrictReplayTests(unittest.TestCase):
    def cells(self):
        return [dict(phase='primary', system=system, attempt_id=system+'-original',
                     model='test', task_id='task', seed=0)
                for system in ('ours', 'unconstrained')]

    def test_strict_identity_and_budgets_only_change_ours(self):
        normal = configure_cells(self.cells(), 'test', interface='sequential-holes-v1')
        strict = configure_cells(self.cells(), 'test', interface='sequential-holes-v1', strict_completion=True)
        self.assertNotEqual(normal[0]['attempt_id'], strict[0]['attempt_id'])
        self.assertIsNone(strict[0]['experiment_config']['answer_tokens'])
        self.assertTrue(strict[0]['experiment_config']['strict_completion'])
        self.assertNotIn('strict_completion', normal[0]['experiment_config'])
        self.assertEqual(normal[1], strict[1])
        self.assertEqual(configure_cells(self.cells()), self.cells())

    def test_requires_explicit_sequential_cohort(self):
        for interface, experiment in [('full', 'test'), ('concise-v1','test'), ('sequential-holes-v1',None)]:
            with self.assertRaisesRegex(ValueError, 'Strict completion requires'):
                configure_cells(self.cells(), experiment, interface=interface, strict_completion=True)
        with self.assertRaisesRegex(ValueError, 'boolean'):
            configure_cells(self.cells(), 'test', interface='sequential-holes-v1', strict_completion='yes')

    def test_strict_runner_uses_preparation_no_shared_budget_and_no_lazy_prewarm(self):
        cell = configure_cells(self.cells(), 'test', interface='sequential-holes-v1', strict_completion=True)[0]
        prepared = dict(case=dict(schema={'const':1}, task='task', source=''),
                        compiled=dict(status='compiled', artifact={}), compile_seconds=.1)
        generated = dict(result=dict(status='success', value=1), trace=[], output='1', messages=[],
                         completion_manifest={'status':'certified'}, completion_guarantee='schema-level-bounded-v1')
        module = SimpleNamespace(Session=FakeSession, StopRequest=StopRequest, seed_phase=lambda _: None)
        with patch('torch.cuda.reset_peak_memory_stats'), \
             patch('torch.cuda.max_memory_allocated', return_value=0), \
             patch('implementation.sequential_run.prepare_strict_source', return_value=prepared) as prepare, \
             patch('implementation.headroom_replay_ours.prepare_ours', side_effect=AssertionError('Old compiler budget')), \
             patch('implementation.live_comparison.HoleMasks') as masks, \
             patch('implementation.sequential_holes.generate_sequential', return_value=generated) as generate, \
             patch.object(FakeSession, 'reason', side_effect=AssertionError('No initial reasoning')):
            row = replay.run_attempt(SimpleNamespace(config=SimpleNamespace(vocab_size=100)), FakeTokenizer(), cell,
                dict(effective_schema={'const':1}, backend_schema={'const':1}), module, {}, None)
        self.assertEqual(row['status'], 'success', row)
        self.assertIsNone(row['budgets']['final'])
        self.assertTrue(generate.call_args.kwargs['strict'])
        self.assertIsNone(generate.call_args.kwargs['final_budget'])
        self.assertEqual(row['completion_manifest'], generated['completion_manifest'])
        self.assertEqual(row['completion_guarantee'], generated['completion_guarantee'])
        prepare.assert_called_once()
        masks.return_value.prewarm.assert_not_called()

    def test_uncertified_schema_is_not_runtime_or_token_failure(self):
        cell = configure_cells(self.cells(), 'test', interface='sequential-holes-v1', strict_completion=True)[0]
        prepared = dict(case=dict(schema={'type':'object'}, task='task', source=''),
                        compiled=dict(status='error', code='COMPLETION_UNCERTIFIED'), compile_seconds=0.)
        module = SimpleNamespace(Session=FakeSession, StopRequest=StopRequest, seed_phase=lambda _: None)
        with patch('torch.cuda.reset_peak_memory_stats'), \
             patch('torch.cuda.max_memory_allocated', return_value=0), \
             patch('implementation.sequential_run.prepare_strict_source', return_value=prepared), \
             patch('implementation.sequential_holes.generate_sequential') as generate:
            row = replay.run_attempt(None, FakeTokenizer(), cell,
                dict(effective_schema={'type':'object'}, backend_schema={'type':'object'}), module, {}, None)
        self.assertEqual(row['status'], 'unsupported_schema')
        self.assertEqual(row['compiler_error_code'], 'COMPLETION_UNCERTIFIED')
        self.assertEqual(row['calls'], [])
        generate.assert_not_called()

    def test_cli_dry_run_records_new_configuration_without_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, '-m', 'implementation.headroom_replay', '--model', 'Qwen/Qwen3-8B',
                       '--systems', 'ours', '--tasks', 'benchmark-stress-35', '--output', directory,
                       '--experiment-id', 'strict-test', '--hole-prompt-interface', 'sequential-holes-v1',
                       '--strict-completion', '--mask-mode', '1', '--dry-run']
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            cell = json.loads(result.stdout)['cells'][0]
            self.assertTrue(cell['experiment_config']['strict_completion'])
            self.assertIsNone(cell['experiment_config']['answer_tokens'])
            self.assertEqual(cell['experiment_config']['mask_mode'], 1)


if __name__ == '__main__':
    unittest.main()
