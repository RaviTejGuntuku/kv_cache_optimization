import json
from decimal import Decimal
from io import BytesIO
from pathlib import Path
import unittest
from zipfile import ZipFile

from benchmarking.grammar_headroom import experiment_inspector as view


class ExperimentInspectorTests(unittest.TestCase):
    def test_all_records_preserve_collection_provenance(self):
        data = view.catalog()
        self.assertEqual(data['record_count'], 150)
        self.assertEqual(len({r['key'] for r in data['rows']}), 150)
        self.assertEqual(sum(r['source']=='expanded' for r in data['rows']),72)
        self.assertEqual(sum(r['source']=='headroom' for r in data['rows']),44)
        self.assertIn('NOT frozen',data['scope'])
        self.assertTrue(all(r['key'] in r['same_schema_records'] for r in data['rows']))
        self.assertTrue(any(len(r['same_schema_records'])>1 for r in data['rows']))

    def test_task_original_input_and_schema_unchanged(self):
        d=view.detail('expanded/T06')
        original=next(t for t in json.loads(view.MANIFESTS['expanded'].read_text(),parse_float=Decimal)['tasks'] if t['id']=='T06')
        self.assertEqual(d['task'],original)
        self.assertEqual(d['provenance']['upstream_id'],'eval-255')
        self.assertIn('North Passage 3',d['task']['input']['prompt_or_description'])
        self.assertIn('if',d['effective_schema'])
        with self.assertRaises(ValueError):view.detail('../../etc/passwd')

    def test_bundle_contains_all_schemas_and_index(self):
        with ZipFile(BytesIO(view.schema_bundle())) as z:
            self.assertEqual(len(z.namelist()),151)
            self.assertEqual(json.loads(z.read('headroom/benchmark-stress-43.schema.json'),parse_float=Decimal),
                             view.detail('headroom/benchmark-stress-43')['effective_schema'])
            self.assertEqual(json.loads(z.read('index.json'))['record_count'],150)

    def test_review_selections_and_authored_witnesses(self):
        from jsonschema import Draft202012Validator
        selection = view.review_selection()
        keys = {r['key'] for r in view.catalog()['rows']}
        for name, count in [('initial',12), ('final',60), ('rejection_addendum',3)]:
            self.assertEqual(len(selection[name]), count)
            self.assertEqual(len(set(selection[name])), count)
            self.assertTrue(set(selection[name]) <= keys)
        self.assertTrue({r['key'] for r in selection['removed_from_main']}.isdisjoint(selection['final']))
        for key in selection['final']:
            task = view.detail(key)['task']
            self.assertEqual(task['schema_origin'], 'original')
            self.assertEqual(task['task_origin'], 'original')
            self.assertNotIn(task.get('upstream_record',{}).get('style'), ['minimal','direct'])
        self.assertFalse(set(selection['final']) & set(selection['supporting_features']))
        for task in view.tasks('boundary'):
            Draft202012Validator.check_schema(task['schema'])
            Draft202012Validator(task['schema']).validate(task['reference'])
        features = view.schema_features({'properties': {'required': {'type':'string'}},
                                         'const': {'oneOf': []}, 'unknown': True})
        self.assertNotIn('oneOf', features)
        self.assertNotIn('unknown', features)
        self.assertIn('/properties/required/type', features['type'])

    def test_added_extraction_tasks(self):
        from jsonschema import Draft202012Validator
        tasks = view.tasks('additions')
        self.assertEqual(len(tasks), 25)
        old = {(t.get('benchmark'),t.get('upstream_id')) for t in view.tasks('expanded')}
        for task in tasks:
            self.assertNotIn((task['benchmark'],task['upstream_id']), old)
            self.assertEqual(task['schema_origin'],'original')
            Draft202012Validator.check_schema(task['schema'])
            Draft202012Validator(task['schema']).validate(task['reference'])
            self.assertTrue(task['input']['prompt_or_description'])
            self.assertEqual(task['benchmark'],'mdonigian')
            self.assertEqual(task['input']['prompt_or_description'],task['upstream_record']['prompt'])
            self.assertEqual(task['upstream_record']['style'],'extraction')
        self.assertFalse(any('/E-research-' in key for key in view.review_selection()['final']))

    def test_slow_summary_and_lazy_call_match_raw(self):
        root=Path('experiments/results')
        if not (root/view.SLOW_RUN/'attempts'/(view.SLOW_ID+'.json')).exists():
            self.skipTest('Local saved slow attempt unavailable')
        summary=view.slow(root)
        self.assertEqual(summary['hole_count'],686)
        self.assertEqual(summary['answer_tokens'],17069)
        self.assertEqual(summary['output_bytes'],32768)
        self.assertEqual(len(summary['calls']),687)
        self.assertNotIn('input_text',summary['calls'][1])
        self.assertNotIn('input_ids',summary['calls'][1])
        self.assertEqual(summary['experiment_config']['hole_prompt_interface'],'concise-v1')
        detail=view.slow(root,index=1)
        self.assertEqual(detail['input_text'],view.slow_record(str(root.resolve()))['calls'][1]['input_text'])
        self.assertEqual(detail['metadata']['target'],'/acquisition/binning_camera')
        self.assertNotIn('input_ids',detail)
        with self.assertRaises(ValueError):view.slow(root,index=-1)
        self.assertEqual(view.slow(root,document='schema')['title'],'oscem-schemas')


if __name__=='__main__': unittest.main()
