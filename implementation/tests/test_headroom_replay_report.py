import hashlib
import json
import unittest
from experiments.analysis.headroom_replay_report import analyze,score_wire,schema_digest,markdown

DIALECT='https://json-schema.org/draft/2020-12/schema'


class HeadroomReplayReport(unittest.TestCase):
    def setUp(self):
        self.schema={'$schema':DIALECT,'type':'object','properties':{'id':{'type':'integer'}},'required':['id']}
        self.manifest=json.dumps(dict(tasks=[dict(id='task',schema=self.schema,schema_sha256=schema_digest(self.schema))])).encode()
        self.snapshot=b'{"frozen":"source"}'
        self.models=[dict(id='model-a',revision='pin-a'),dict(id='model-b',revision='pin-b')]

    def record(self,system='unconstrained',**changes):
        record=dict(task_id='task',model='model-a',revision='pin-a',system=system,phase='primary',seed=0,
            attempt_id='attempt-'+system,manifest_sha256=hashlib.sha256(self.manifest).hexdigest(),
            frozen_snapshot_sha256=hashlib.sha256(self.snapshot).hexdigest(),schema_sha256=schema_digest(self.schema),
            effective_schema=self.schema,status='success',output='{"id":1}',schema_valid=True,
            timings={'T_request':2.5,'T_final':1.5},budgets={'reasoning':4096,'final':4096,'request_seconds':600})
        record.update(changes)
        return (system+'.json',json.dumps(record).encode())

    def report(self,attempts=(),started=()):
        return analyze(self.manifest,self.snapshot,self.models,attempts,started)

    def test_full_expected_grid_and_started_only_stay_pending(self):
        report=self.report([self.record()], [self.record('ours',status=None)])
        self.assertEqual(report['expected_rows'],10)
        self.assertEqual(report['finalized_rows'],1)
        self.assertEqual(sum(r['outcome']=='pending' for r in report['rows']),9)
        ours=next(r for r in report['rows'] if r['model']=='model-a' and r['system']=='ours')
        self.assertTrue(ours['started']);self.assertFalse(ours['finalized']);self.assertIsNone(ours['seconds'])
        self.assertIn('PARTIAL',markdown(report))
        self.assertEqual(report['progress_counts'],{'finalized':1,'not_started':8,'started_without_final':1})
        self.assertEqual(ours['progress_state'],'started_without_final')
        self.assertEqual(report['matched']['groups'],0)

    def test_matched_comparison_retains_rejections_and_excludes_partial_groups(self):
        systems=['unconstrained','xgrammar','xgrammar_any_order','llguidance','ours']
        records=[self.record(system,status='unsupported_schema' if system=='ours' else 'success') for system in systems]
        records.append(self.record(model='model-b',revision='pin-b'))
        report=self.report(records)
        self.assertEqual(report['matched']['groups'],1)
        self.assertEqual(report['matched']['total_groups'],2)
        ours=next(r for r in report['matched']['summary'] if r['system']=='ours')
        self.assertEqual(ours['expected'],1)
        self.assertEqual(ours['valid'],0)
        self.assertEqual(ours['rejection'],1)

    def test_independent_invalidity_ignores_claimed_valid(self):
        report=self.report([self.record(output='{}',schema_valid=True)])
        row=report['rows'][0]
        self.assertEqual(row['outcome'],'invalid');self.assertEqual(row['failure_kind'],'schema_invalid')
        self.assertEqual(row['validation_errors'][0]['keyword'],'required')
        self.assertTrue(row['raw_validation_disagrees'])

    def test_validator_failure_is_not_generation_failure(self):
        report=self.report([self.record(status='validator_error',schema_valid=None,
                                       stop_reason='ECMAScript pattern oracle failed')])
        row=report['rows'][0]
        self.assertEqual(row['outcome'],'error')
        self.assertEqual(row['failure_kind'],'validator_error')
        self.assertEqual(row['partial_wire'],'{"id":1}')

    def test_failure_categories_and_partial_output(self):
        records=[self.record(status='unsupported_schema',errors=['oneOf rejected']),
            self.record('xgrammar',status='reasoning_incomplete',errors=['reasoning token budget'],output='partial'),
            self.record('xgrammar_any_order',status='incomplete',errors=['final token limit'],output='{"id":'),
            self.record('llguidance',status='incomplete',errors=['request_deadline'],output='partial'),
            self.record('ours',status='runtime_failure',errors=['engine crash'])]
        report=self.report(records)
        rows=report['rows'][:5]
        self.assertEqual([r['failure_kind'] for r in rows],['compile_rejection','reasoning_incomplete',
            'final_token_incomplete','deadline','runtime_error'])
        self.assertEqual(report['finalized_rows'],5)
        self.assertEqual(rows[2]['partial_wire'],'{"id":')
        self.assertEqual(rows[0]['budgets']['final'],4096)
        self.assertEqual(rows[0]['seconds'],2.5)

    def test_revision_manifest_schema_snapshot_and_duplicate_checks(self):
        for change in [dict(revision='wrong'),dict(manifest_sha256='wrong'),dict(schema_sha256='wrong'),
                       dict(frozen_snapshot_sha256='wrong'),dict(effective_schema={}),dict(phase='warm')]:
            with self.subTest(change=change),self.assertRaises(ValueError):self.report([self.record(**change)])
        with self.assertRaises(ValueError):self.report([self.record(),self.record()])

    def test_strict_json_and_single_enclosing_fence(self):
        self.assertEqual(score_wire('```json\n{"id":1}\n```',self.schema)['outcome'],'valid')
        self.assertEqual(score_wire('~~~json\n{"id":1}\n~~~',self.schema)['outcome'],'valid')
        for text in ['{"id":1,"id":2}','{"id":NaN}','prose\n```json\n{"id":1}\n```',
                     '```json\n```json\n{"id":1}\n```\n```']:
            with self.subTest(text=text):
                result=score_wire(text,self.schema)
                self.assertEqual(result['outcome'],'invalid');self.assertEqual(result['failure_kind'],'json_malformed')

    def test_formats_off_exact_decimals_and_boolean_not_integer(self):
        self.assertEqual(score_wire('"not an email"',{'$schema':DIALECT,'type':'string','format':'email'})['outcome'],'valid')
        self.assertEqual(score_wire('{"id":true}',self.schema)['outcome'],'invalid')
        self.assertEqual(score_wire('0.3',{'$schema':DIALECT,'type':'number','multipleOf':0.1})['outcome'],'valid')

    def test_runner_stop_reason_and_partial_output_contract(self):
        report=self.report([self.record('xgrammar',status='incomplete',stop_reason='final_token_budget',
            output='',partial_output='{"id":',final_tokens=4096,reasoning_tokens=12)])
        row=next(r for r in report['rows'] if r['model']=='model-a' and r['system']=='xgrammar')
        self.assertEqual(row['failure_kind'],'final_token_incomplete')
        self.assertEqual(row['partial_wire'],'{"id":')
        self.assertEqual(row['final_tokens'],4096)

    def test_context_and_generic_incomplete_do_not_claim_token_exhaustion(self):
        report=self.report([self.record(status='context_limit',stop_reason='context full'),
                           self.record('ours',status='incomplete',stop_reason='HOLE_LIMIT_EXCEEDED')])
        self.assertEqual(report['rows'][0]['failure_kind'],'context_limit')
        self.assertEqual(report['rows'][4]['failure_kind'],'final_incomplete')

    def test_run_metadata_keeps_hardware_packages_and_checks_identity(self):
        run=dict(model='model-a',revision='pin-a',manifest_sha256=hashlib.sha256(self.manifest).hexdigest(),
            frozen_snapshot_sha256=hashlib.sha256(self.snapshot).hexdigest(),hardware={'gpu':'test'},
            packages={'xgrammar':'test-version'},code_sha256={'runner':'test-hash'},planned_cells=[])
        report=analyze(self.manifest,self.snapshot,self.models,[],run_files=[('run.json',json.dumps(run).encode())])
        self.assertEqual(report['runs'][0]['metadata']['packages']['xgrammar'],'test-version')
        run['revision']='wrong'
        with self.assertRaises(ValueError):
            analyze(self.manifest,self.snapshot,self.models,[],run_files=[('run.json',json.dumps(run).encode())])


class CompilerCoverageReport(unittest.TestCase):
    def fixture(self):
        import tempfile
        from pathlib import Path
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        metadata = dict(manifest_sha256='manifest', compiler_sha256='old',
                        max_output_bytes=32768, numeric_profile={}, max_recursive_calls=128)
        old = dict(id='task', schema_sha256='schema', result=dict(status='error',
                   code='CONSTRUCTION_UNAVAILABLE', path='#/value', message='Exact reason'))
        for name in ['headroom-before', 'headroom-final']:
            path = root / name
            path.mkdir()
            (path / 'metadata.json').write_text(json.dumps(metadata))
        (root / 'headroom-before/results.jsonl').write_text(json.dumps(old) + '\n')
        (root / 'headroom-before/summary.json').write_text(json.dumps(dict(total=1)))
        return root, old

    def test_partial_cpu_audit_preserves_pending_and_exact_reason(self):
        from experiments.analysis.headroom_replay_report import compiler_coverage
        root, old = self.fixture()
        (root / 'headroom-final/results.jsonl').write_text('{"id":')
        result = compiler_coverage(root)
        self.assertFalse(result['complete'])
        self.assertEqual(result['current']['observed'], 0)
        self.assertIsNone(result['rows'][0]['current'])
        self.assertEqual(result['rows'][0]['before']['result']['message'], 'Exact reason')
        self.assertNotIn('finalized_rows', result)

    def test_complete_cpu_audit_and_changed_schema_guard(self):
        from experiments.analysis.headroom_replay_report import compiler_coverage
        root, old = self.fixture()
        new = dict(old, result=dict(status='compiled'))
        (root / 'headroom-final/results.jsonl').write_text(json.dumps(new) + '\n')
        (root / 'headroom-final/summary.json').write_text(json.dumps(dict(total=1)))
        result = compiler_coverage(root)
        self.assertTrue(result['complete'])
        self.assertEqual(result['before']['compiled'], 0)
        self.assertEqual(result['current']['compiled'], 1)
        new['schema_sha256'] = 'changed'
        (root / 'headroom-final/results.jsonl').write_text(json.dumps(new) + '\n')
        with self.assertRaisesRegex(ValueError, 'schema mismatch'):
            compiler_coverage(root)

    def test_release_checkpoint_selected_only_when_complete(self):
        import shutil
        from experiments.analysis.headroom_replay_report import compiler_coverage
        root, old = self.fixture()
        (root / 'headroom-final/results.jsonl').write_text(json.dumps(old) + '\n')
        shutil.copytree(root / 'headroom-final', root / 'headroom-release')
        self.assertIn('headroom-final', compiler_coverage(root)['current']['source'])
        (root / 'headroom-release/summary.json').write_text(json.dumps(dict(total=1)))
        self.assertIn('headroom-release', compiler_coverage(root)['current']['source'])


class ContinuationCohorts(unittest.TestCase):
    def test_disjoint_cohorts_and_immutable_baseline(self):
        import tempfile
        from pathlib import Path
        from experiments.analysis.headroom_replay_report import attach_continuation_cohorts, SYSTEMS
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / 'continuation-20261127'
            directory.mkdir()
            raw = root / 'protected.json'
            raw.write_text('immutable')
            cells = [dict(model='model', task_id=task, system=system, attempt_id=task+system)
                     for task in ['old', 'new'] for system in SYSTEMS]
            manifest = dict(hashes=dict(manifest_sha256='manifest'), protected_cells=cells[:5], pending_cells=cells[5:])
            (directory / 'pending-manifest.json').write_text(json.dumps(manifest))
            (directory / 'baseline-artifact-hashes.json').write_text(json.dumps(dict(artifacts=[
                dict(path='protected.json', sha256=hashlib.sha256(raw.read_bytes()).hexdigest())])))
            rows = [dict(cell, finalized=cell['task_id']=='old', outcome='valid' if cell['task_id']=='old' else 'pending',
                         failure_kind='valid' if cell['task_id']=='old' else 'pending') for cell in cells]
            report = dict(manifest_sha256='manifest', rows=rows)
            attach_continuation_cohorts(report, root)
            self.assertEqual([s['matched']['groups'] for s in report['cohorts']['summaries']], [1, 0])
            self.assertEqual([s['finalized'] for s in report['cohorts']['summaries']], [5, 0])
            self.assertEqual(rows[0]['cohort'], 'original')
            self.assertEqual(rows[-1]['cohort'], 'continuation')
            raw.write_text('overwritten')
            with self.assertRaisesRegex(ValueError, 'Protected replay artifact changed'):
                attach_continuation_cohorts(report, root)
