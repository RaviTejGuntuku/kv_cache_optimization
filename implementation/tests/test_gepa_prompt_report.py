import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from experiments.analysis.gepa_prompt_report import build, events, summarize


class GepaReportTests(unittest.TestCase):
    def fixture(self, root, stage='optimize'):
        d=root/('screen-fixture' if stage=='evaluate' else 'pilot');d.mkdir()
        (d/'manifest.json').write_text(json.dumps(dict(stage=stage,model='model',split=dict(screen=['a','b'],validation=['v1','v2','v3','v4']))))
        return d

    def document(self,d,n,task,passed=True):
        p=d/'documents'/n;p.mkdir(parents=True)
        (p/'result.json').write_text(json.dumps(dict(id=task,status='valid_completion',schema_valid=True,optimizer_semantic=dict(passed=passed),output='</pre><script>bad</script>',calls=[dict(input_text='exact prompt\n',text='answer')])) )

    def test_optimizer_calls_not_screen_accuracy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);d=self.fixture(root);self.document(d,'00001','a');self.document(d,'00002','a')
            (d/'optimizer').mkdir();(d/'optimizer/events.jsonl').write_text('\n'.join(json.dumps(dict(kind='evaluation')) for _ in range(2)))
            r=summarize(d)
            self.assertIsNone(r['screen']);self.assertEqual(r['metric_calls'],2);self.assertEqual(r['distinct_tasks'],1);self.assertEqual(r['validation_denominator'],4)
            original=(d/'documents/00001/result.json').read_bytes();build(root)
            page=(root/'report/pilot-00001.html').read_text()
            self.assertNotIn('<script>bad</script>',page);self.assertIn('&lt;script&gt;',page);self.assertIn('exact prompt\n',page)
            self.assertEqual(original,(d/'documents/00001/result.json').read_bytes())
            self.assertEqual(original,(root/'report/raw/pilot/documents/00001/result.json').read_bytes())

    def test_screen_partial_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=self.fixture(Path(tmp),'evaluate');self.document(d,'00001','a',None)
            r=summarize(d)['screen'];self.assertEqual((r['observed'],r['pending'],r['automatic_unresolved']),(1,1,1))
            self.document(d,'00002','a',True);r=summarize(d)['screen'];self.assertEqual(r['observed'],0);self.assertEqual(r['duplicate_task_ids'],['a']);self.assertEqual(r['automatic_pass'],0)

    def test_incomplete_final_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'events.jsonl';p.write_text('{"kind":"evaluation"}\n{"kind":')
            self.assertEqual(len(events(p)),1)
            p.write_text('bad\n{"kind":"evaluation"}')
            with self.assertRaises(json.JSONDecodeError):events(p)

    def test_source_review_separate_and_exact_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=self.fixture(Path(tmp),'evaluate');self.document(d,'00001','a',False)
            manifest=json.loads((d/'manifest.json').read_text());manifest['task_manifest_sha256']='manifest'
            (d/'manifest.json').write_text(json.dumps(manifest))
            result=d/'documents/00001/result.json'
            review=dict(manifest_sha256='manifest',decisions=[dict(task_id='a',decision='pass',
                raw_result_sha256=hashlib.sha256(result.read_bytes()).hexdigest())])
            (d/'source_review.json').write_text(json.dumps(review))
            counts=summarize(d)['screen']
            self.assertEqual((counts['automatic_pass'],counts['automatic_fail'],counts['reviewed_pass']),(0,1,1))
            result.write_text(result.read_text()+' ')
            counts=summarize(d)['screen'];self.assertEqual(counts['reviewed_pass'],0);self.assertEqual(counts['reviewed_unknown'],1)

    def test_generic_cohort_discovery_and_no_improvement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);d=self.fixture(root);d.rename(root/'future-trace-search');d=root/'future-trace-search'
            (d/'optimizer').mkdir()
            (d/'optimizer/frozen_candidate.json').write_text(json.dumps(dict(validation_score=.5,validation_scores=[.5,.5],candidates=[{},{}])))
            report=build(root)
            self.assertEqual(report[0]['name'],'future-trace-search')
            self.assertIn('(no improvement)',(root/'report/index.html').read_text())

    def test_original60_uses_confirmed_plan_not_observed_count(self):
        from experiments.analysis.gepa_prompt_report import evaluation_selection
        manifest=dict(stage='evaluate',split=dict(screen=['a'],confirmation=['a','b','c']))
        self.assertEqual(evaluation_selection('original60-seed',manifest)[0],['a','b','c'])
        self.assertEqual(evaluation_selection('screen-control',manifest)[0],['a'])
        self.assertIsNone(evaluation_selection('unknown-evaluate',manifest)[0])
        self.assertEqual(evaluation_selection('original60-seed',{**manifest,'selected_ids':['b']})[0],['b'])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);d=root/'original60-seed';d.mkdir()
            (d/'manifest.json').write_text(json.dumps(manifest))
            self.document(d,'00001','b')
            result=summarize(d)
            self.assertIsNone(result['screen'])
            self.assertEqual(result['evaluation']['scheduled'],3)
            self.assertEqual(result['evaluation']['observed'],1)
            self.assertEqual(result['evaluation']['unexpected_task_ids'],[])
            self.assertEqual(result['evaluation']['pending'],2)

    def test_compact_screen_subset_never_uses_full_denominator(self):
        from experiments.analysis.gepa_prompt_report import compact_comparisons, comparison_tables
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);d=root/'original60-hidden-seed-qwen8';d.mkdir()
            manifest=dict(stage='evaluate',model='qwen',schema_context='omit',split=dict(screen=['a','b'],confirmation=['a','b','c']),template=dict(initial_instruction='seed',instructions={'value':'question'}))
            (d/'manifest.json').write_text(json.dumps(manifest))
            self.document(d,'00001','a');self.document(d,'00002','c')
            report=summarize(d);groups=compact_comparisons([report])
            self.assertEqual(groups['typed_seed_screen'][0]['counts']['scheduled'],2)
            self.assertEqual(groups['typed_seed_screen'][0]['counts']['observed'],1)
            self.assertEqual(groups['full_suite'][0]['counts']['scheduled'],3)
            self.assertEqual(groups['full_suite'][0]['counts']['observed'],2)
            self.assertIn('1 / 2',comparison_tables([report]))
            manifest['template']=dict(initial_instruction='',instructions={})
            (d/'manifest.json').write_text(json.dumps(manifest))
            groups=compact_comparisons([summarize(d)])
            self.assertEqual(groups['typed_seed_screen'],[])
            self.assertEqual(len(groups['empty_bundle_screen']),1)

    def test_compact_comparison_surfaces_configuration_difference(self):
        from experiments.analysis.gepa_prompt_report import comparison_tables
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);reports=[]
            for index,visibility in enumerate(['omit','include']):
                d=root/f'screen-qwen-{visibility}-typed-seed';d.mkdir()
                (d/'manifest.json').write_text(json.dumps(dict(stage='evaluate',model='qwen',schema_context=visibility,source_revision=str(index),split=dict(screen=['a']),template=dict(initial_instruction='seed',instructions={'value':'question'}))))
                self.document(d,'00001','a');reports.append(summarize(d))
            html=comparison_tables(reports)
            self.assertIn('Task sets: matched',html)
            self.assertIn('Configuration differences: source_revision',html)
