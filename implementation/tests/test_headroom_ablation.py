import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from implementation import headroom_replay as replay
from implementation import headroom_replay_ours as ours
from implementation.headroom_ablation import configure_cells, check_output_ledger
from implementation.tests.test_headroom_replay import FakeSession, FakeTokenizer, StopRequest
from implementation.tests.test_headroom_replay_ours import Session, Runtime, packet, prepared


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, manifest, _, cls.hashes = replay.load_inputs()
        cls.cells = replay.plan(manifest, replay.MODEL_REGISTRY[0][0], cls.hashes,
                                ['benchmark-stress-42'])

    def test_default_primary_identity_unchanged_and_ablation_ids_disjoint(self):
        self.assertEqual(configure_cells(self.cells), self.cells)
        primary_ids = {x['attempt_id'] for x in self.cells}
        all_ids = set()
        for budget in (4096, 8192, 16384):
            full = configure_cells(self.cells, 'test-v1', budget, 'full')
            concise = configure_cells(self.cells, 'test-v1', budget, 'concise-v1')
            for a, b in zip(full, concise):
                self.assertEqual(a['phase'], 'prompt_budget_ablation')
                self.assertEqual(a['attempt_id'] == b['attempt_id'], a['system'] != 'ours')
                self.assertIn(a['primary_attempt_id'], primary_ids)
                all_ids.update((a['attempt_id'], b['attempt_id']))
        self.assertEqual(len(all_ids), 18)
        self.assertFalse(all_ids & primary_ids)

    def test_modified_configuration_requires_explicit_experiment(self):
        for budget, interface in [(8192, 'full'), (4096, 'concise-v1')]:
            with self.assertRaisesRegex(ValueError, 'experiment-id'):
                configure_cells(self.cells, answer_tokens=budget, interface=interface)

    def test_separate_output_contract_cannot_overwrite_primary_or_other_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            primary = root / 'primary'
            (primary / 'started').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, 'fresh'):
                check_output_ledger(primary, 'test-v1', self.hashes, create=True)
            target = root / 'ablation'
            check_output_ledger(target, 'test-v1', self.hashes)
            self.assertFalse(target.exists())
            check_output_ledger(target, 'test-v1', self.hashes, create=True)
            check_output_ledger(target, 'test-v1', self.hashes, create=True)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                check_output_ledger(target, 'different', self.hashes)
            with self.assertRaisesRegex(ValueError, 'Primary'):
                check_output_ledger(target, None, self.hashes)

    def test_baseline_budget_changes_but_reasoning_and_sampling_stay_fixed(self):
        cell = next(c for c in configure_cells(self.cells, 'test-v1', 16384, 'concise-v1')
                    if c['system'] == 'unconstrained')
        module = SimpleNamespace(Session=FakeSession, StopRequest=StopRequest, seed_phase=lambda _: None)
        with patch('torch.cuda.reset_peak_memory_stats'), patch('torch.cuda.max_memory_allocated', return_value=0):
            result = replay.run_attempt(None, FakeTokenizer(), cell,
                dict(effective_schema={'type': 'integer'}, backend_schema={'type': 'integer'}), module, {}, None)
        self.assertEqual([c['budget'] for c in result['calls']], [4096, 16384])
        self.assertEqual(result['budgets'], dict(reasoning=4096, final=16384, request_seconds=600))
        self.assertTrue(result['schema_valid'])

    def test_concise_hole_records_exact_interface_and_shared_budget(self):
        session = Session([('1', 'eos'), ('2', 'eos')])
        runtime = Runtime([dict(status='need_input'), dict(status='need_input'), dict(status='success', value=2)])
        masks = Mock(); masks.make.return_value = Mock(), 'test'
        with patch.object(ours, 'RuntimeSession', return_value=runtime), patch.object(ours, 'prompt_packet', side_effect=packet):
            result = ours.generate_ours(session, prepared(), masks, dict(text='Shared reasoning'),
                                       8192, prompt_interface='concise-v1')
        self.assertEqual(session.budgets, [8192, 8190])
        self.assertEqual(result['generated_tokens'], 4)
        for index, call in enumerate(session.calls):
            self.assertEqual(call['hole']['index'], index)
            self.assertEqual(call['hole']['prompt_stats']['version'], 'concise-hole-v1')
            self.assertFalse(call['hole']['prompt_stats']['allow_failure_frames'])
        text = session.tokenizer.templates[0][0][0]['content']
        self.assertIn('Shared reasoning', text)
        self.assertNotIn('!FAIL', text)

    def test_failed_context_call_keeps_prompt_metadata_without_retry(self):
        session = Session([])
        def fail(ids, budget, **kwargs):
            session.calls.append(dict(input_ids=ids, output_ids=[], finish_reason=None))
            raise StopRequest('context_limit', 'test context limit')
        session.generate = Mock(side_effect=fail)
        runtime = Runtime([dict(status='need_input')])
        masks = Mock(); masks.make.return_value = Mock(), 'test'
        with patch.object(ours, 'RuntimeSession', return_value=runtime), patch.object(ours, 'prompt_packet', side_effect=packet):
            with self.assertRaises(StopRequest):
                ours.generate_ours(session, prepared(), masks, dict(text='reason'), prompt_interface='concise-v1')
        self.assertEqual(session.generate.call_count, 1)
        self.assertEqual(session.calls[0]['hole']['index'], 0)
        self.assertEqual(runtime.sent, [])
