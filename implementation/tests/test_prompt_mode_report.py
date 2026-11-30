import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from experiments.analysis.prompt_mode_report import build_report,render_html


class PromptModeReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.raw=self.root/'raw';self.raw.mkdir()
        self.tasks=[dict(id=k,schema={'type':'string'},input={'text':k}) for k in ('a','b')]
        taskfile=self.root/'tasks.json';taskfile.write_text(json.dumps({'tasks':self.tasks}))
        review=self.root/'reviews.json';review.write_text('{"decisions":[]}')
        self.spec=dict(protocol='test',task_manifest=str(taskfile),task_manifest_sha256=hashlib.sha256(taskfile.read_bytes()).hexdigest(),
            tasks=['a','b'],reviews=str(review),configs=[dict(id='c'+str(i),interface='semantic_questions',schema_context='omit',decoding='greedy') for i in range(8)],
            model='model',model_revision='modelrev',source_revision='source',reasoning=False,seed=0,repetitions=1,retries=0,
            generation_seconds=300,prompt_style='upstream',cross_document_kv=False,within_document_kv=True)
        self.specfile=self.root/'spec.json';self.specfile.write_text(json.dumps(self.spec))
        for config in self.spec['configs']:
            directory=self.raw/config['id'];(directory/'evaluations').mkdir(parents=True)
            manifest={**self.spec,**config}
            (directory/'manifest.json').write_text(json.dumps(manifest))
            self.write_row(config['id'],'a')
        self.write_row('c0','b')

    def write_row(self,config,task):
        source=next(t for t in self.tasks if t['id']==task)
        row=dict(id=task,system='ours',status='success',schema=source['schema'],original_input=source['input'],
            schema_valid=True,output='"answer"',generation_ran=True,schema_context='omit',decoding='greedy',
            generation_interface='semantic_questions',reasoning=False,seed=0,retries=0,
            timing={'output_latency_seconds':1.5},mask_metrics={'removed_mass_sum':0.25})
        path=self.raw/config/'evaluations'/(task+'.json');path.write_text(json.dumps(row));return path

    def report(self):
        return build_report(self.raw,self.specfile,scorer=lambda task,value:{'passed':True,'status':'scored'})

    def test_partial_intersection_and_preserved_raw(self):
        before={str(p):p.read_bytes() for p in self.raw.rglob('*.json')}
        report=self.report()
        self.assertEqual(report['matched_completed_tasks'],['a'])
        self.assertEqual(report['configurations']['c0']['summary']['observed'],2)
        self.assertEqual(report['configurations']['c1']['summary']['pending'],1)
        self.assertEqual(report['configurations']['c0']['matched_summary']['observed'],1)
        self.assertIn('Pending',render_html(report))
        self.assertEqual(before,{str(p):p.read_bytes() for p in self.raw.rglob('*.json')})
        (self.raw/'c7'/'evaluations'/'a.json').unlink()
        self.assertEqual(self.report()['matched_completed_tasks'],[])

    def test_duplicate_result_rejected(self):
        path=self.raw/'c0'/'evaluations'/'a.json'
        (path.parent/'duplicate.json').write_bytes(path.read_bytes())
        with self.assertRaisesRegex(ValueError,'Duplicate result'):self.report()

    def test_manifest_mode_and_source_mismatch_rejected(self):
        path=self.raw/'c0'/'manifest.json';original=json.loads(path.read_text())
        for key,value in [('schema_context','include'),('source_revision','wrong'),('model','wrong')]:
            modified={**original,key:value};path.write_text(json.dumps(modified))
            with self.assertRaisesRegex(ValueError,'mismatch'):self.report()
        path.write_text(json.dumps(original))

    def test_row_mode_and_input_mismatch_rejected(self):
        path=self.raw/'c0'/'evaluations'/'a.json';original=json.loads(path.read_text())
        for key,value in [('decoding','sampled'),('schema',{'type':'number'}),('original_input',{})]:
            path.write_text(json.dumps({**original,key:value}))
            with self.assertRaisesRegex(ValueError,'mismatch'):self.report()

    def test_html_escapes_output(self):
        path=self.raw/'c0'/'evaluations'/'a.json';row=json.loads(path.read_text());row['output']='"<script>bad</script>"';path.write_text(json.dumps(row))
        page=render_html(self.report())
        self.assertNotIn('<script>bad',page);self.assertIn('&lt;script&gt;',page)


if __name__=='__main__':unittest.main()
