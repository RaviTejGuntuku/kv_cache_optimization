import json
from pathlib import Path
import tempfile
import unittest

from benchmarking.setup.finalize_headroom_results import _inventory
from .analyze_schema_stress import analyze, validate, verify
from .schema_stress_protocol import grid, score
from .study_catalog import load_catalog, read_study_details


class SchemaStressResultsTests(unittest.TestCase):
    def test_diagnostic_order_is_nonsemantic_but_diagnostic_content_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'pilot';self.fixture(root)
            path=next(p for p in (root/'raw').glob('*/final.json')
                      if json.loads(p.read_text())['task']['task_id']=='benchmark-stress-12')
            row=json.loads(path.read_text());row['output']='{}'
            row.update(score(row['output'],row['schema']))
            self.assertGreater(len(row['errors']),1)
            row['errors'].reverse();path.write_text(json.dumps(row))
            self.assertTrue(validate(root)['passed'])
            row['errors'].pop();path.write_text(json.dumps(row))
            self.assertFalse(validate(root)['checks']['scoring_recomputes'])

    def test_full_allocation_requires_matching_pilot_implementation_and_tasks(self):
        import hashlib
        from .schema_stress_pipeline import full_minutes
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'pilot';self.fixture(root)
            path=root/'run_manifest.json'
            manifest=json.loads(path.read_text())
            spec=Path('experiments/specs/20261108__benchmark_schema_stress/tasks.json')
            manifest['task_manifest_sha256']=hashlib.sha256(spec.read_bytes()).hexdigest()
            source=Path('benchmarking/grammar_headroom/schema_stress_protocol.py')
            manifest['code_hashes']={source.name:hashlib.sha256(source.read_bytes()).hexdigest()}
            manifest['code_hashes']['schema_stress_pipeline.py']='old-administrative-driver'
            def save():
                path.write_text(json.dumps(manifest))
                (root/'artifact_inventory.json').write_text(json.dumps(dict(files=_inventory(root))))
            save()
            self.assertEqual(full_minutes(root),60)
            manifest['code_hashes'][source.name]='0'*64;save()
            with self.assertRaisesRegex(ValueError,'Implementation changed'):
                full_minutes(root)
            manifest['code_hashes'][source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
            manifest['task_manifest_sha256']='0'*64;save()
            with self.assertRaisesRegex(ValueError,'Task manifest changed'):
                full_minutes(root)

    def test_expanded_study_pilot_and_full_sizing(self):
        import hashlib
        from .schema_stress_pipeline import full_minutes
        spec=Path('experiments/specs/20261108__schema_stress_24')
        tasks=json.loads((spec/'tasks.json').read_text())
        self.assertEqual(len(grid(tasks,'full')),384)
        pilot=grid(tasks,'pilot')
        self.assertEqual(len(pilot),16)
        self.assertEqual(len({r['task']['task_id'] for r in pilot}),4)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'pilot';self.fixture(root,spec)
            path=root/'run_manifest.json';manifest=json.loads(path.read_text())
            manifest.update(spec_root=str(spec),task_manifest_sha256=hashlib.sha256((spec/'tasks.json').read_bytes()).hexdigest(),code_hashes={})
            path.write_text(json.dumps(manifest))
            (root/'artifact_inventory.json').write_text(json.dumps(dict(files=_inventory(root))))
            self.assertEqual(full_minutes(root),345)

    def fixture(self, root, spec=Path('experiments/specs/20261108__benchmark_schema_stress')):
        tasks=json.loads((spec/'tasks.json').read_text())
        cells=grid(tasks,'pilot')
        (root/'raw').mkdir(parents=True)
        manifest=dict(experiment='schema_stress',phase='pilot',planned_cells=cells,started_at=0,
                      finished_at=600,attention_recording=False,budgets=dict(reasoning=4096,final=4096))
        (root/'run_manifest.json').write_text(json.dumps(manifest))
        for cell in cells:
            schema=json.loads(Path(cell['task']['schema_path']).read_text())
            witness=json.loads(Path(cell['task']['examples_path']).read_text())['valid'][0]
            output=json.dumps(witness)
            row=dict(**cell,schema=schema,output=output,prompt='fixture',reasoning='fixture reasoning',
                     calls=[],decisions=[],seconds=1,generated_tokens=10,reasoning_tokens=5,final_tokens=5,
                     **score(output,schema))
            folder=root/'raw'/cell['attempt_id'];folder.mkdir()
            (folder/'final.json').write_text(json.dumps(row))
        (root/'pilot_validation.json').write_text(json.dumps(validate(root)))
        (root/'artifact_inventory.json').write_text(json.dumps(dict(files=_inventory(root))))

    def test_verified_analysis_registers_run_and_links_each_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            root=base/'20261108T000000Z__schema_stress_pilot'
            self.fixture(root)
            self.assertTrue(analyze(root)['passed'])
            self.assertTrue(verify(root)['passed'])  # Analysis does not alter inventory.
            catalog=load_catalog(base)
            self.assertEqual(len(catalog['rows']),16)
            row=catalog['rows'][0]
            self.assertEqual(row['study_id'],root.name)
            self.assertEqual(catalog['studies'][0]['valid'],16)
            self.assertEqual(catalog['studies'][0]['planned'],16)
            self.assertIn('/study-artifact?',catalog['studies'][0]['artifact_base'])
            self.assertIn('attempt='+row['attempt_id'],row['results_url'])
            self.assertFalse(row['trace_available'])
            self.assertTrue((root/'analysis/performance.png').exists())
            summary=json.loads((root/'analysis/summary.json').read_text())
            self.assertEqual(sum(g['planned'] for g in summary['by_required_depth']),16)
            planned=json.loads((root/'run_manifest.json').read_text())['planned_cells']
            expected=next(c for c in planned if c['attempt_id']==row['attempt_id'])
            self.assertEqual(row['required_depth_estimate'],expected['task']['required_depth_estimate'])

    def test_tamper_or_missing_raw_cell_blocks_analysis_and_full_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';self.fixture(root)
            path=next((root/'raw').glob('*/final.json'))
            row=json.loads(path.read_text());row['output']='{}';path.write_text(json.dumps(row))
            self.assertFalse(validate(root)['passed'])
            with self.assertRaises(ValueError):
                analyze(root)
            path.unlink()
            self.assertFalse(validate(root)['checks']['complete_grid'])

    def test_unverified_or_incomplete_study_is_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'20261108T000000Z__schema_stress_pilot';self.fixture(root)
            (root/'analysis').mkdir()
            (root/'analysis/latest.json').write_text('{"rows":[]}')
            self.assertEqual(load_catalog(tmp)['studies'],[])

    def test_repeated_study_methods_keep_distinct_labels_for_aggregate_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            for stamp in ['20261108T000000Z','20261109T000000Z']:
                root=Path(tmp)/(stamp+'__schema_stress_pilot')
                self.fixture(root);analyze(root)
            catalog=load_catalog(tmp)
            self.assertEqual(len(catalog['studies']),2)
            self.assertEqual(len({s['label'] for s in catalog['studies']}),2)

    def test_catalog_loads_generation_details_on_demand_without_changing_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'20261109T000000Z__schema_stress_pilot';self.fixture(root)
            path=next((root/'raw').glob('*/final.json'));r=json.loads(path.read_text())
            r['calls']=[dict(input_ids=[1,2],input_text='full original context',text='response')]
            r['decisions']=[dict(path=[],value=7,schema=dict(type='integer'))]
            path.write_text(json.dumps(r));before=path.read_bytes()
            (root/'artifact_inventory.json').write_text(json.dumps(dict(files=_inventory(root))))
            analyze(root)
            row=next(r for r in load_catalog(tmp)['rows'] if r['attempt_id']==path.parent.name)
            self.assertEqual(row['calls'],[])
            self.assertNotIn('schema',row['decisions'][0])
            self.assertIn('/study-details?',row['details_url'])
            details=read_study_details(tmp,root.name,path.parent.name)
            self.assertEqual(details['calls'][0]['input_text'],'full original context')
            self.assertNotIn('input_ids',details['calls'][0])
            self.assertEqual(details['decisions'][0]['schema'],dict(type='integer'))
            self.assertEqual(path.read_bytes(),before)
            with self.assertRaises(ValueError):
                read_study_details(tmp,root.name,'../run_manifest.json')


if __name__=='__main__':
    unittest.main()
