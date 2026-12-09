import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from implementation import original60_deterministic_comparison as study
from implementation.prompt_template_bundle import default_template_bundle


class ComparisonTests(unittest.TestCase):
    def test_schedule_exact_cells(self):
        tasks = [{'id': str(i)} for i in range(60)]
        cells = [(t['id'], s) for t, s in study.schedule(tasks)]
        self.assertEqual(len(cells), 240)
        self.assertEqual(len(set(cells)), 240)
        self.assertEqual([s for _, s in cells[:4]], list(study.SYSTEMS))
        ours = list(study.schedule(tasks, ('ours',)))
        self.assertEqual(len(ours), 60)
        self.assertEqual({system for _, system in ours}, {'ours'})

    def test_semantics_independent_of_schema(self):
        with patch.object(study, 'score', return_value={'passed': True}) as scorer:
            row = dict(status='invalid_json', output='```json\n{"x":1}\n```', schema_valid=False)
            verdict, framing = study.semantic_result({}, row)
            self.assertTrue(verdict['passed'])
            self.assertEqual(framing, 'single_json_fence')
            self.assertFalse(row['schema_valid'])
            scorer.reset_mock()
            verdict, _ = study.semantic_result({}, dict(status='generation_deadline', output='{}'))
            self.assertIsNone(verdict['passed'])
            scorer.assert_not_called()

    def test_routing_and_no_retries(self):
        calls = []
        def evaluate(task, system, *args, **kwargs):
            calls.append((system, kwargs))
            return dict(status='valid_completion', schema_valid=True, output='{}',
                        timing={'resident_request_seconds': 1})
        with tempfile.TemporaryDirectory() as tmp:
            ev = SimpleNamespace(args=SimpleNamespace(output=Path(tmp), seed=0, weight_precision='bf16',max_hole_tokens=4096,context_headroom_tokens=8,hole_token_limits={'test':{'/x':32}}),
                tokenizer=SimpleNamespace(encode=lambda *a, **k: []), model=SimpleNamespace(config=SimpleNamespace(vocab_size=1)), eos={0},
                vocabulary=None, backend=None, session_type=None, model_id='Qwen/Qwen3-8B',
                revision='pinned', counter=0, seconds_remaining=lambda: 300)
            baseline = SimpleNamespace(compilers={})
            with patch.object(study.resident, 'BaselineArtifacts', return_value=baseline), \
                 patch.object(study.shared, 'prepare', return_value=(None, {'status':'prepared','preparation_seconds':2})) as prepare, \
                 patch.object(study.resident, 'evaluate', side_effect=evaluate), \
                 patch.object(study, 'score', return_value={'passed':True}):
                study.run(ev, [{'id':'test','schema':{}}], default_template_bundle())
            self.assertEqual(prepare.call_count,4)
            for call in prepare.call_args_list:
                self.assertIsNone(call.args[-1])
                self.assertEqual(call.kwargs,dict(max_hole_tokens=4096,context_headroom_tokens=8,hole_token_limits={'/x':32}))
            manifest=json.loads((Path(tmp)/'comparison.json').read_text())
            self.assertEqual(manifest['max_hole_tokens'],4096)
            self.assertEqual(ev.counter, 4)
            self.assertEqual(len(calls), 4)
            for system, options in calls:
                self.assertEqual(options['decoding'], 'greedy')
                self.assertEqual(options['baseline_forced_tokens'], system in {'xgrammar_ordered','xgrammar_any_order'})
                self.assertEqual(options['template_bundle'] is not None, system == 'ours')
            rows = list(Path(tmp).glob('evaluations/*/result.json'))
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(json.loads(p.read_text())['joint_valid'] for p in rows))


if __name__ == '__main__': unittest.main()
