import json
import tempfile
import unittest
from pathlib import Path

from benchmarking.grammar_headroom.study_catalog import RUNS, load_catalog, read_study_details


class CatalogTests(unittest.TestCase):
    def test_new_smoke_study_stays_separate_and_preserves_details(self):
        with tempfile.TemporaryDirectory() as directory:
            name='20261109T214028Z__structured_generation_headroom_smoke'
            root=Path(directory)/name
            (root/'analysis').mkdir(parents=True)
            cell=dict(attempt_id='a'*24,model='model',task_id='task')
            (root/'run_manifest.json').write_text(json.dumps(dict(experiment='structured_generation_headroom',
                phase='primary',purpose='integration_smoke',planned_cells=[cell])))
            (root/'analysis/latest.json').write_text(json.dumps(dict(rows=[dict(**cell,phase='primary',status='schema_error',calls=[])])))
            (root/'analysis/validation.json').write_text('{"passed":true}')
            raw=root/'raw'/cell['attempt_id']
            raw.mkdir(parents=True)
            (raw/'final.json').write_text(json.dumps(dict(calls=[dict(text='raw')],decisions=[])))
            catalog=load_catalog(directory)
            entry=next(s for s in catalog['studies'] if s['id']==name)
            self.assertEqual(entry['experiment'],'structured_generation_headroom')
            self.assertEqual(entry['phase'],'pilot')
            self.assertEqual(read_study_details(directory,name,cell['attempt_id'])['calls'],[dict(text='raw')])

    def test_same_attempt_id_in_different_studies_preserves_sources_and_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            ids = list(RUNS)[2:4]
            for run_id in ids:
                root = base / run_id
                root.mkdir()
                (root / 'latest.json').write_text(json.dumps({'rows': [
                    {'attempt_id': 'abc', 'phase': 'main', 'schema_ok': False}
                ]}))
            (base / ids[0] / 'fence-stripped-analysis.json').write_text(
                json.dumps({'rows': [{'attempt_id': 'abc', 'schema_ok': True}]}))
            catalog = load_catalog(base)
            self.assertEqual([r['study_id'] for r in catalog['rows']], ids)
            self.assertEqual([r['schema_ok'] for r in catalog['rows']], [True, False])

    def test_legacy_incomplete_and_reused_records_keep_their_meaning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / next(iter(RUNS)) / 'core/analysis'
            root.mkdir(parents=True)
            record = dict(run_id='old', finish_reason='deadline', scores={'schema_compliance': False},
                          reused_from='control', policy='FULL', capacity=8192, output='[', diagnostic={})
            task = dict(model='model', task_id='task', input='prompt', schema={}, benchmark='SchemaBench', runs=[record])
            (root / 'latest.json').write_text(json.dumps({'tasks': [task]}))
            row = load_catalog(directory)['rows'][0]
            self.assertIsNone(row['schema_ok'])
            self.assertEqual(row['completion'], 'deadline')
            self.assertEqual(row['reused_from'], 'control')
            self.assertIsNone(row['condition']['retention'])
            self.assertEqual(row['condition']['context_label'], 'capacity 8192 tokens')


if __name__ == '__main__':
    unittest.main()
