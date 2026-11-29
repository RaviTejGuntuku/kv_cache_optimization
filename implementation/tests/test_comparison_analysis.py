"""Reject mixed/duplicated measurement records; expose incomplete observed grids."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from implementation.analyze_comparison import analyze


class ComparisonAnalysisTests(unittest.TestCase):
    def test_conformance_keeps_failures_and_unmeasured_tasks_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manifest=root/'manifest.json';raw=root/'raw.json'
            tasks=[dict(id=identity,schema={'type':'boolean'},schema_sha256='fixture',
                        target_outcome='valid_task_completion') for identity in ['A','B','C','D']]
            tasks.append(dict(id='E',schema=False,schema_sha256='fixture',target_outcome='UNSUPPORTED_COMBINATION'))
            manifest.write_text(json.dumps(dict(tasks=tasks)))
            outcomes=[('A',dict(status='success',value=True),True),
                      ('B',dict(status='success',value='wrong'),False),
                      ('C',dict(status='error',code='EVIDENCE_MISSING'),None),
                      ('E',dict(status='error',code='UNSUPPORTED_COMBINATION'),None)]
            raw.write_text(json.dumps(dict(results=[dict(id=identity,system='ours',schema_sha256='fixture',
                result=result,schema_valid=valid) for identity,result,valid in outcomes])))
            summary=analyze(raw,manifest)['conformance']['ours']
            self.assertEqual(summary,dict(generation_targets=4,valid_completions=1,invalid_outputs=1,
                no_document=1,unmeasured_generation=['D'],rejection_targets=1,
                matching_rejection_codes=1,unmeasured_rejections=[]))

    def test_provenance_duplicates_and_missing_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manifest=root/'manifest.json';raw=root/'raw.json'
            manifest.write_text(json.dumps({'tasks':[
                dict(id=identity,schema={'type':'boolean'},schema_sha256='fixture')
                for identity in ['A','B']]}))
            digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
            rows=[dict(id=identity,system=system,schema_sha256='fixture',schema_valid=True,
                       result=dict(status='success',value=True))
                  for identity,system in [('A','ours'),('A','plain'),('B','ours')]]
            report=dict(manifest_sha256=digest,results=rows)
            raw.write_text(json.dumps(report))
            result=analyze(raw,manifest)
            self.assertEqual(result['observed_matrix']['missing_pairs'],[dict(id='B',system='plain')])
            report['results']=rows+[rows[0]];raw.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,'Duplicate'):analyze(raw,manifest)
            report['results']=rows;report['manifest_sha256']='wrong';raw.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,'Manifest'):analyze(raw,manifest)

    def test_interface_compiler_rejection_needs_no_validation_flag(self):
        from unittest.mock import patch
        from implementation.analyze_interfaces import analyze as analyze_interface
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'docs/benchmark_contract_tasks';folder.mkdir(parents=True)
            manifest=folder/'tasks.json'
            manifest.write_text(json.dumps({'tasks':[dict(id='A',schema=False,schema_sha256='fixture')]}))
            raw=root/'raw.json'
            report=dict(completion_policy='conformance_only',manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),reasoning=False,
                        max_generated_tokens=20,results=[dict(id='A',prompt_style='concise',schema_sha256='fixture',
                        generated_tokens=0,result=dict(status='error',code='UNSATISFIABLE_SCHEMA'))])
            raw.write_text(json.dumps(report))
            with patch('implementation.analyze_interfaces.ROOT',root):
                result=analyze_interface(raw)
            self.assertEqual(result['completion_policy'],'conformance_only')
            self.assertIsNone(result['results'][0]['schema_valid'])
            self.assertEqual(result['results'][0]['failure_code'],'UNSATISFIABLE_SCHEMA')
