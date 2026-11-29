"""Frozen replay provenance, immutable attempts, phase protocol, and decoding."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from implementation import headroom_replay as replay


class StopRequest(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class FakeTokenizer:
    eos_token_id = 99
    def decode(self, tokens, **kwargs):
        return '1' if tokens == [1] else 'partial'
    def encode(self, text, **kwargs):
        return list(text)


class FakeSession:
    def __init__(self, *args, **kwargs):
        self.config, self.calls, self.counters = {}, [], {}
        self.eos = {99}
    def sync(self): pass
    def reason(self, prompt, budget):
        self.calls.append(dict(phase='reasoning', output_ids=[2], budget=budget, prompt=prompt))
        return dict(text='reason', final_ids=[2])
    def generate(self, ids, budget, **kwargs):
        call = dict(phase='final', output_ids=[1, 99], finish_reason='eos', budget=budget)
        self.calls.append(call)
        return call
    def measured_components(self): return {}


class HeadroomReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot, cls.manifest, cls.representations, cls.hashes = replay.load_inputs()

    def test_frozen_grid_has_880_distinct_primary_cells_and_pins(self):
        cells = [cell for model, revision in replay.MODEL_REGISTRY
                 for cell in replay.plan(self.manifest, model, self.hashes)]
        self.assertEqual(len(cells), 880)
        self.assertEqual(len({c['attempt_id'] for c in cells}), 880)
        self.assertTrue(all(c['phase'] == 'primary' and c['seed'] == 0 for c in cells))
        self.assertEqual({c['revision'] for c in cells}, {r for _, r in replay.MODEL_REGISTRY})

    def test_pilot_selection_reuses_primary_ids(self):
        model = replay.MODEL_REGISTRY[0][0]
        full = replay.plan(self.manifest, model, self.hashes)
        pilot = replay.plan(self.manifest, model, self.hashes, ['benchmark-stress-35', 'benchmark-control-01'])
        self.assertEqual(len(pilot), 10)
        self.assertTrue({c['attempt_id'] for c in pilot} <= {c['attempt_id'] for c in full})

    def test_phase_seed_matches_frozen_protocol(self):
        frozen = replay.frozen_module(self.snapshot['implementation']['structured_generation_protocol.py'], 'test_protocol')
        for model, _ in replay.MODEL_REGISTRY:
            for phase in ['reasoning', 'final']:
                self.assertEqual(replay.rng_seed(model, 'benchmark-stress-35', 0, phase),
                                 frozen.rng_seed(model, 'benchmark-stress-35', 0, phase))

    def test_post_fix_selection_is_separate_and_only_selected_method(self):
        model = replay.MODEL_REGISTRY[2][0]
        tasks = ['benchmark-stress-10']
        primary = replay.plan(self.manifest, model, self.hashes, tasks)
        rerun = replay.plan(self.manifest, model, self.hashes, tasks, ['ours'], 'post_fix')
        self.assertEqual(len(rerun), 1)
        self.assertEqual(rerun[0]['system'], 'ours')
        self.assertEqual(rerun[0]['phase'], 'post_fix')
        self.assertNotIn(rerun[0]['attempt_id'], {r['attempt_id'] for r in primary})

    def test_effective_and_backend_schema_dialects_and_original_prompt(self):
        for task in self.manifest['tasks']:
            representation = self.representations[task['id']]
            self.assertEqual(task['schema'], representation['effective_schema'])
            self.assertEqual(representation['backend_schema']['$schema'], replay.DIALECT)
            self.assertEqual(replay.prompt_for(task['schema']), replay.STEM + '\nSchema:\n' + json.dumps(task['schema']))
            self.assertEqual(representation['frozen_backend_schema'], self.snapshot['backend_schemas'][task['id']])

    def test_immutable_completion_and_interrupted_started_never_retry(self):
        cell = replay.plan(self.manifest, replay.MODEL_REGISTRY[0][0], self.hashes)[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(replay.attempt_state(root, cell), 'pending')
            marker = root / 'started' / (cell['attempt_id'] + '.json')
            replay.write_immutable(marker, cell)
            self.assertEqual(replay.attempt_state(root, cell), 'interrupted_unmeasured')
            with self.assertRaises(FileExistsError):
                replay.write_immutable(marker, dict(cell, changed=True))
            self.assertEqual(json.loads(marker.read_text()), cell)
            replay.write_immutable(root / 'attempts' / (cell['attempt_id'] + '.json'), dict(cell, status='success'))
            self.assertEqual(replay.attempt_state(root, cell), 'completed')
            self.assertFalse(list(root.rglob('.pending-*')))

    def test_existing_identity_mismatch_is_not_silently_skipped(self):
        cell = replay.plan(self.manifest, replay.MODEL_REGISTRY[0][0], self.hashes)[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            replay.write_immutable(root / 'started' / (cell['attempt_id'] + '.json'), dict(cell, revision='wrong'))
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                replay.attempt_state(root, cell)

    def test_anyorder_override_preserves_other_frozen_flags(self):
        class Compiler:
            def compile_json_schema(self, schema, **kwargs): return schema, kwargs
        for order in [False, True]:
            schema, flags = replay.AnyOrderCompiler(Compiler(), order).compile_json_schema({}, any_order=False, strict_mode=False)
            self.assertEqual(flags, dict(any_order=order, strict_mode=False))

    def test_strict_json_duplicatekeys_one_fence_and_formats_off(self):
        self.assertTrue(replay.score_output('```json\n{"x":1}\n```', {'type':'object'})['schema_valid'])
        self.assertFalse(replay.score_output('{"x":1,"x":2}', {})['schema_valid'])
        self.assertFalse(replay.score_output('NaN', {})['schema_valid'])
        self.assertFalse(replay.score_output('!FAIL EVIDENCE_MISSING', {})['schema_valid'])
        self.assertTrue(replay.score_output('"not-an-email"', {'type':'string','format':'email'})['schema_valid'])

    def test_exact_token_bytes_and_special_tokens_export(self):
        info = SimpleNamespace(special_token_ids=[2], stop_token_ids=[3], decoded_vocab=[b'a', b'\xff', b'special', b'eos'], dump_metadata=lambda:'metadata')
        tokenizer = SimpleNamespace(eos_token_id=3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'vocabulary.json'
            first = replay.export_vocabulary(info, tokenizer, {3}, path)
            self.assertEqual(json.loads(path.read_text())['vocabulary'], [[97], [255], [], []])
            self.assertEqual(replay.export_vocabulary(info, tokenizer, {3}, path), first)

    def test_frozen_phase_order_budgets_and_sampling_applied(self):
        cell = next(c for c in replay.plan(self.manifest, replay.MODEL_REGISTRY[0][0], self.hashes) if c['system']=='unconstrained')
        phases = []
        module = SimpleNamespace(Session=FakeSession, StopRequest=StopRequest, seed_phase=phases.append)
        representation = dict(effective_schema={'type':'integer'}, backend_schema={'type':'integer'})
        with patch('torch.cuda.reset_peak_memory_stats'), patch('torch.cuda.max_memory_allocated', return_value=0):
            result = replay.run_attempt(None, FakeTokenizer(), cell, representation, module, {}, None)
        self.assertEqual(result['status'], 'success')
        self.assertTrue(result['schema_valid'])
        self.assertEqual([call['budget'] for call in result['calls']], [4096,4096])
        self.assertEqual(phases, [replay.rng_seed(cell['model'],cell['task_id'],0,p) for p in ['reasoning','final']])
        self.assertEqual(result['effective_generation_config'], dict(do_sample=True,temperature=.6,top_p=.95,top_k=20,min_p=None))

    def test_validator_exception_preserves_completed_generation(self):
        cell = next(c for c in replay.plan(self.manifest, replay.MODEL_REGISTRY[0][0], self.hashes) if c['system']=='unconstrained')
        module = SimpleNamespace(Session=FakeSession, StopRequest=StopRequest, seed_phase=lambda seed:None)
        representation = dict(effective_schema={'type':'integer'}, backend_schema={'type':'integer'})
        with patch('torch.cuda.reset_peak_memory_stats'), patch('torch.cuda.max_memory_allocated', return_value=0), \
             patch.object(replay, 'score_output', side_effect=ValueError('ECMAScript pattern oracle failed')):
            result = replay.run_attempt(None, FakeTokenizer(), cell, representation, module, {}, None)
        self.assertEqual(result['status'], 'validator_error')
        self.assertIsNone(result['schema_valid'])
        self.assertEqual(result['output'], '1')
        self.assertEqual(len(result['calls']), 2)
        self.assertIn('T_validate', result['timings'])
        self.assertIn('validation_traceback', result)


if __name__ == '__main__':
    unittest.main()
