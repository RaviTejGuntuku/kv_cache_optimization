"""Inspection must preserve fixture precision and never infer generation scores."""
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest
from benchmarking.grammar_headroom.expanded_comparison_view import overview,detail


class ExpandedComparisonView(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory();self.addCleanup(self.directory.cleanup)
        self.path=Path(self.directory.name)/'tasks.json'
        self.path.write_text('''{"scope":"Development fixture","tasks":[
          {"id":"same-as-old","schema_sha256":"schema-a","benchmark":"Example","schema_origin":"original",
           "task_origin":"authored_prompt","target_outcome":"valid_task_completion",
           "schema":{"type":"number","const":0.12345678901234567890123456789},
           "input":{"prompt_or_description":"Copy the exact value.\\nDo not round.","source":"source text"},
           "reference":9007199254740993,"probes":[{"expected_valid":false,"instance":false}],
           "source_aliases":["original-fixture"]},
          {"id":"reject","schema_sha256":"schema-b","benchmark":"Example","target_outcome":"UNSUPPORTED_FEATURE",
           "schema":false,"input":{"prompt_or_description":"Generate"},"probes":[]}
        ]}''')

    def test_overview_marks_all_tasks_pending_even_existing_ids(self):
        data=overview(self.path)
        self.assertEqual(data['count'],2)
        self.assertEqual(data['targets'],{'valid_task_completion':1,'UNSUPPORTED_FEATURE':1})
        self.assertTrue(all(t['status']=='Pending expanded evaluation' for t in data['tasks']))
        self.assertFalse(any('schema_valid' in t for t in data['tasks']))

    def test_detail_preserves_exact_numbers_source_and_provenance(self):
        data=detail('same-as-old',self.path)
        self.assertIn('0.12345678901234567890123456789',data['schema_text'])
        self.assertEqual(data['reference_text'],'9007199254740993')
        self.assertEqual(data['prompt'],'Copy the exact value.\nDo not round.')
        self.assertIn('source text',data['input_text'])
        self.assertIn('original-fixture',data['provenance_text'])
        self.assertEqual(json.loads(data['schema_text'],parse_float=Decimal)['const'],Decimal('0.12345678901234567890123456789'))
        self.assertFalse(json.loads(data['probes_text'])[0]['expected_valid'])

    def test_unknown_task_rejected_and_missing_reference_explicit(self):
        with self.assertRaises(ValueError):detail('../tasks',self.path)
        self.assertEqual(detail('reject',self.path)['reference_text'],'No reference fixture supplied.')

    def write_report(self,**changes):
        import hashlib
        path=Path(self.directory.name)/'report.json'
        report=dict(manifest_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
            raw_sha256='raw',complete=False,expected_rows=2,observed_rows=1,completed_rows=1,
            systems=['plain'],summary={'plain':{'valid':1,'invalid':0,'no_document':0,'incomplete':0,'missing':1}},
            rows=[dict(id='same-as-old',schema_sha256='schema-a',system='plain',repetition=0,
                       outcome='valid',seconds=1.2,reason='',value=9007199254740993),
                  dict(id='reject',schema_sha256='schema-b',system='plain',repetition=0,
                       outcome='missing',seconds=None,reason='No measurement')])
        report.update(changes);path.write_text(json.dumps(report));return path

    def test_partial_measured_report_keeps_missing_rows_unscored(self):
        path=self.write_report();data=overview(self.path,path)
        self.assertFalse(data['measured']['complete'])
        self.assertEqual(data['tasks'][0]['results'][0]['outcome'],'valid')
        self.assertEqual(data['tasks'][1]['results'][0]['outcome'],'missing')
        self.assertIsNone(data['tasks'][1]['results'][0]['seconds'])
        result=detail('same-as-old',self.path,path)['results'][0]
        self.assertEqual(result['output_text'],'9007199254740993')

    def test_mismatched_manifest_never_attaches_results(self):
        path=self.write_report(manifest_sha256='old-run')
        data=overview(self.path,path)
        self.assertIsNone(data['measured'])
        self.assertIn('manifest hash differs',data['result_error'])
        self.assertTrue(all(not task['results'] for task in data['tasks']))
        self.assertEqual(detail('same-as-old',self.path,path)['results'],[])

    def test_schema_mismatch_and_duplicate_rows_are_rejected(self):
        path=self.write_report();report=json.loads(path.read_text())
        report['rows'][0]['schema_sha256']='wrong'
        path.write_text(json.dumps(report))
        self.assertIn('schema hash differs',overview(self.path,path)['result_error'])
        path=self.write_report();report=json.loads(path.read_text())
        report['rows'].append(report['rows'][0]);path.write_text(json.dumps(report))
        self.assertIn('duplicate',overview(self.path,path)['result_error'])

    def test_request_preview_collapses_whitespace_without_changing_exact_request(self):
        data=overview(self.path)
        task=data['tasks'][0]
        self.assertEqual(task['request_preview'],'Copy the exact value. Do not round.')
        self.assertEqual(task['request_text'],'Copy the exact value.\nDo not round.')
        self.assertEqual(detail(task['id'],self.path)['prompt'],task['request_text'])

    def test_long_request_stays_searchable_beyond_preview(self):
        data=json.loads(self.path.read_text())
        request='Construct a resource.\n'+('detail '*60)+'Kubernetes RuntimeClass'
        data['tasks'][0]['input']['prompt_or_description']=request
        self.path.write_text(json.dumps(data))
        task=overview(self.path)['tasks'][0]
        self.assertLessEqual(len(task['request_preview']),240)
        self.assertTrue(task['request_preview'].endswith('…'))
        self.assertNotIn('RuntimeClass',task['request_preview'])
        self.assertIn('RuntimeClass',task['request_text'])
        self.assertEqual(detail(task['id'],self.path)['prompt'],request)
