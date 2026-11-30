"""Real GEPA CPU integration with fake deterministic evaluator/reflection, not GPU evidence."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from implementation.gepa_prompt_optimizer import optimize_templates

@unittest.skipUnless(importlib.util.find_spec('gepa'),'Install pinned optimizer requirements in .venv-prompt-opt')
class GEPAIntegration(unittest.TestCase):
    def run_optimizer(self,root,reflection=None,evaluator=None,**kwargs):
        return optimize_templates({'value':'Extract the requested value.'},[{'id':'train-A'}],[{'id':'valid-B'}],
            evaluator=evaluator or (lambda candidate,task:dict(status='success',schema_valid=True,
                semantic_pass='source evidence' in candidate['value'],feedback='Prefer explicit source evidence.')),
            reflection=reflection or (lambda messages:json.dumps({'value':'Extract the requested value using source evidence.'})),
            run_dir=root,max_metric_calls=8,**kwargs)
    def test_actual_gepa_improves_exports_ancestry_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';result=self.run_optimizer(root)
            self.assertEqual(result['validation_score'],1)
            self.assertGreaterEqual(len(result['candidates']),2)
            self.assertGreater(result['reflection_calls'],0)
            self.assertLessEqual(result['metric_calls'],8)
            self.assertTrue((root/'gepa').exists())
            self.assertTrue((root/'frozen_candidate.json').exists())
            bundle=json.loads((root/'template_bundle.json').read_text())
            self.assertEqual(bundle['version'],'semantic-prompt-template-v1')
            with self.assertRaises(FileExistsError):self.run_optimizer(root)
    def test_bad_candidate_rejected_logged_not_evaluated(self):
        seen=[]
        def evaluator(candidate,task):
            seen.append(candidate);return dict(status='success',schema_valid=True,semantic_pass=False,feedback='wrong')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';self.run_optimizer(root,evaluator=evaluator,
                reflection=lambda messages:json.dumps({'value':'Use the answer for train-A.'}))
            self.assertTrue(all('train-A' not in c['value'] for c in seen))
            events=[json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
            self.assertTrue(any(e['kind']=='rejected_candidate' for e in events))
    def test_invalid_schema_success_hard_failure_preserves_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run'
            with self.assertRaisesRegex(RuntimeError,'SCHEMA_INVALID_SUCCESS'):
                self.run_optimizer(root,evaluator=lambda c,t:dict(status='success',schema_valid=False,semantic_pass=True,feedback='invalid'))
            self.assertIn('SCHEMA_INVALID_SUCCESS',(root/'events.jsonl').read_text())
            self.assertFalse((root/'frozen_candidate.json').exists())
    def test_schema_violation_in_proposal_cannot_be_swallowed_by_search(self):
        def evaluator(candidate,task):
            proposed='source evidence' in candidate['value']
            return dict(status='success',schema_valid=not proposed,semantic_pass=proposed,feedback='Use source evidence.')
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError,'SCHEMA_INVALID_SUCCESS'):
                self.run_optimizer(Path(tmp)/'run',evaluator=evaluator)

    def test_real_gepa_multiple_example_minibatch_respects_budget(self):
        calls=[]
        def evaluator(candidate,task):
            calls.append(task['id'])
            return dict(status='success',schema_valid=True,
                        semantic_pass='source evidence' in candidate['value'],feedback='Use source evidence.')
        with tempfile.TemporaryDirectory() as tmp:
            result=optimize_templates({'value':'Extract accurately.'},
                [{'id':'train-a'},{'id':'train-b'},{'id':'train-c'}],[{'id':'valid-d'}],
                evaluator=evaluator,reflection=lambda messages:json.dumps({'value':'Extract using source evidence.'}),
                run_dir=Path(tmp)/'run',max_metric_calls=8,reflection_minibatch_size=3)
            self.assertEqual(result['validation_score'],1)
            self.assertEqual(result['reflection_minibatch_size'],3)
            self.assertEqual(result['metric_calls'],8)
            self.assertEqual(len(calls),8)
            self.assertEqual(result['reflection_calls'],1)

    def test_minibatch_size_must_be_positive_integer(self):
        for size in (0,-1,True,1.5):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError,'POSITIVE_REFLECTION'):
                    self.run_optimizer(Path(tmp)/'run',reflection_minibatch_size=size)

    def test_partitions_and_seed_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'CONTAMINATION'):
                optimize_templates({'value':'train-A answer'},[{'id':'train-A'}],[{'id':'valid-B'}],
                    evaluator=None,reflection=None,run_dir=Path(tmp)/'bad')

if __name__=='__main__':unittest.main()
