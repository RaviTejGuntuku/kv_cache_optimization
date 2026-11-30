import json
from pathlib import Path
import tempfile
import unittest
from experiments.analysis.gepa_prompt_report import build, events, summarize


class GepaReportTests(unittest.TestCase):
    def fixture(self, root, stage='optimize'):
        d=root/'pilot';d.mkdir()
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
