"""Pilot selection and no-retry scheduling without loading a model."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from implementation.optimization_pilot import run_tasks, selected_tasks, TASKS, DIAGNOSTIC_IDS


class OptimizationPilotTests(unittest.TestCase):
    def test_model_revision_pins_and_explicit_override(self):
        from implementation.prompt_model_catalog import pinned_revision, require_text_causal_config
        self.assertEqual(pinned_revision('Qwen/Qwen3-14B'), '40c069824f4251a91eefaf281ebe4c544efd3e18')
        self.assertEqual(pinned_revision('custom/model', 'a'*40), 'a'*40)
        for revision in ('main','v1','abc'):
            with self.assertRaisesRegex(ValueError, 'PINNED_MODEL_REVISION'):
                pinned_revision('custom/model',revision)
        with self.assertRaisesRegex(ValueError,'MULTIMODAL_MODEL_ADAPTER'):
            require_text_causal_config(SimpleNamespace(text_config=object()))

    def test_diagnostic_selection_is_frozen_and_sourceful(self):
        full=selected_tasks(TASKS)
        self.assertEqual(len(full),60)
        self.assertIn('M-eval-287',[t['id'] for t in full])
        self.assertIn('T20',[t['id'] for t in full])
        tasks=selected_tasks(TASKS,DIAGNOSTIC_IDS)
        self.assertEqual(len(tasks),12)
        self.assertTrue(all(t['input']['prompt_or_description'] for t in tasks))
        self.assertIn('M-eval-140',[t['id'] for t in tasks])
        self.assertNotIn('M-eval-287',[t['id'] for t in tasks])
        self.assertNotIn('T20',[t['id'] for t in tasks])
        with self.assertRaises(ValueError):selected_tasks(TASKS,['T19','T19'])

    def test_invalid_decoding_fails_before_preparation(self):
        args = SimpleNamespace(decoding='typo')
        with patch('implementation.optimization_pilot.resident.PreparedSchema.prepare') as prepare:
            with self.assertRaisesRegex(ValueError, 'UNKNOWN_DECODING'):
                run_tasks(args, [], None, None, None, None, None, None)
            prepare.assert_not_called()

    def test_schema_omission_requires_semantic_interface(self):
        for interface in ('questions',):
            with self.assertRaisesRegex(ValueError, 'OMIT_REQUIRES'):
                run_tasks(SimpleNamespace(interface=interface, schema_context='omit'),
                          [], None, None, None, None, None, None)
        run_tasks(SimpleNamespace(interface='semantic_questions', schema_context='omit'),
                  [], None, None, None, None, None, None)

    def test_invalid_style_fails_before_preparation(self):
        for style, interface in [('typo', 'json_stream'), ('extraction_complete', 'questions')]:
            args = SimpleNamespace(prompt_style=style, interface=interface)
            with patch('implementation.optimization_pilot.resident.PreparedSchema.prepare') as prepare:
                with self.assertRaises(ValueError):
                    run_tasks(args, [], None, None, None, None, None, None)
                prepare.assert_not_called()

    def test_existing_result_and_interrupted_reservation_never_generate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'evaluations').mkdir();(root/'started').mkdir()
            (root/'evaluations'/'done.json').write_text('{"status":"valid_completion"}')
            (root/'started'/'interrupted.json').write_text('{}')
            args=SimpleNamespace(output=root)
            with patch('implementation.optimization_pilot.resident.PreparedSchema.prepare') as prepare:
                run_tasks(args,[{'id':'done'},{'id':'interrupted'}],None,None,None,None,None,None)
                prepare.assert_not_called()
            result=json.loads((root/'evaluations'/'interrupted.json').read_text())
            self.assertEqual(result['status'],'interrupted')
            self.assertEqual(result['retries'],0)

    def test_one_ours_generation_with_fresh_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(output=Path(tmp),policy={},interface='json_stream',prompt_style='extraction_complete',decoding='greedy',seed=0,generation_seconds=300)
            task={'id':'test','schema':{'type':'null'}}
            artifact=SimpleNamespace(timings={},close=lambda:None)
            def evaluate(*pos,**kw):
                self.assertEqual(pos[1],'ours')
                self.assertIsNone(pos[3])  # no baseline engines
                self.assertEqual(kw['interface'],'json_stream')
                self.assertEqual(kw['prompt_style'],'extraction_complete')
                self.assertEqual(kw['decoding'],'greedy')
                self.assertEqual(kw['model_id'],'Qwen/Qwen3-8B')
                self.assertEqual(kw['weight_precision'],'bf16')
                self.assertEqual(len(kw['model_revision']),40)
                self.assertEqual(kw['schema_context'],'include')
                self.assertTrue((args.output/'started'/'test.json').exists())
                return dict(status='valid_completion')
            with patch('implementation.optimization_pilot.resident.PreparedSchema.prepare',return_value=artifact), \
                 patch('implementation.optimization_pilot.resident.MemoryProbe',return_value=SimpleNamespace(finish=lambda:{})), \
                 patch('implementation.optimization_pilot.resident.evaluate',side_effect=evaluate) as generate, \
                 patch('implementation.optimization_pilot.finish_row',side_effect=lambda task,row,prep,condition:row):
                run_tasks(args,[task],None,None,257,None,None,None)
                run_tasks(args,[task],None,None,257,None,None,None)
                self.assertEqual(generate.call_count,1)
            result=json.loads((args.output/'evaluations'/'test.json').read_text())
            self.assertEqual(result['prompt_style'],'extraction_complete')
            self.assertEqual(result['decoding'],'greedy')
            self.assertEqual(result['schema_context'],'include')
            self.assertFalse(result['sampling']['do_sample'])
            self.assertEqual(result['sampling']['temperature'],1.)
            self.assertFalse(result['reasoning'])
            self.assertEqual(result['retries'],0)


if __name__=='__main__':unittest.main()
