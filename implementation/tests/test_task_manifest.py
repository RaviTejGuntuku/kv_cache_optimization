import json
from pathlib import Path
import tempfile
import unittest
from implementation.task_manifest import load_manifest
from implementation.semantic_scoring import score


class TaskManifestTests(unittest.TestCase):
    def test_authored_prompts_keep_original_schema_provenance_explicit(self):
        source=Path(__file__).resolve().parents[2]/'docs/numeric_uniqueness_smoke/tasks.json'
        manifest=load_manifest(source)
        self.assertEqual([t['task_origin'] for t in manifest['tasks']],['original','authored_prompt','authored_prompt'])
        self.assertEqual(len({t['schema_sha256'] for t in manifest['tasks']}),1)
        for task in manifest['tasks'][1:]:
            self.assertTrue(score(task,dict(status='success',value=task['reference']))['passed'])
            wrong=dict(task['reference'],telemetry_tags=[999])
            self.assertFalse(score(task,dict(status='success',value=wrong))['passed'])
        del manifest['tasks'][1]['task_origin']
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'manifest.json';path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'ORIGINAL_PROMPT_CHANGED'):load_manifest(path)

    def test_supplemental_extraction_and_required_outcomes(self):
        source=Path(__file__).resolve().parents[2]/'docs/v26_corpus_smoke/tasks.json'
        manifest=load_manifest(source)
        self.assertEqual(len(manifest['tasks']),6)
        self.assertTrue(all(t['target_outcome']=='valid_task_completion' for t in manifest['tasks']))
        extracted=next(t for t in manifest['tasks'] if t['schema_origin']=='extracted_subschema')
        self.assertEqual(extracted['id'],'D12-core-fields')
        from implementation.tests.check_contract_tasks import digest
        import copy
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'manifest.json'
            missing=copy.deepcopy(manifest);del missing['tasks'][0]['target_outcome']
            path.write_text(json.dumps(missing))
            with self.assertRaisesRegex(ValueError,'MISSING_TARGET_OUTCOME'):load_manifest(path)
            changed=copy.deepcopy(manifest)
            task=next(t for t in changed['tasks'] if t['schema_origin']=='extracted_subschema')
            task['schema']['minItems']=0;task['schema_sha256']=digest(task['schema'])
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,'EXTRACTED_SCHEMA_CHANGED'):load_manifest(path)

    def test_preflight_checks_native_values_and_expected_errors(self):
        from implementation.preflight_tasks import preflight
        from implementation.tests.check_contract_tasks import digest
        task=dict(id='preflight',schema_origin='authored',schema={'type':'boolean'},
                  input={'prompt_or_description':'Choose a boolean.'},reference=True,
                  target_outcome='valid_task_completion',probes=[dict(instance=True,expected_valid=True),
                                                               dict(instance='true',expected_valid=False)])
        task['schema_sha256']=digest(task['schema']);task['input_sha256']=digest(task['input'])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'manifest.json'
            path.write_text(json.dumps(dict(version='targeted-contract-stress-v1',tasks=[task])))
            result=preflight(path)
            self.assertTrue(result['passed'],result)
            self.assertEqual(len(result['tasks'][0]['probes']),2)
            task['target_outcome']='UNSUPPORTED_FEATURE'
            path.write_text(json.dumps(dict(version='targeted-contract-stress-v1',tasks=[task])))
            self.assertFalse(preflight(path)['passed'])
