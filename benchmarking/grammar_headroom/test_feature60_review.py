import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zlib
from benchmarking.grammar_headroom import feature60_review as api


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.path=self.root/'model/rep-0/evaluations/a.json';self.path.parent.mkdir(parents=True)
        packed=bytes([5]); step=dict(mask_bits_zlib_base64=base64.b64encode(zlib.compress(packed)).decode(),
            mask_encoding='zlib-base64-packbits-little',mask_packed_sha256=hashlib.sha256(packed).hexdigest(),
            mask_vocab_size=3,token=2,argmax_token=1,allowed_tokens=2)
        self.record=dict(schema={'type':'string'},output='"a"',original_input='Extract a',calls=[dict(
            output_ids=[0,2],input_text='Prompt',text='a',forced_spans=[dict(output_offset=0,token_ids=[0])])],
            mask_metrics=dict(per_step=[step]),semantic_score=dict(passed=True))
        self.path.write_text(json.dumps(self.record));(self.root/'model/vocabulary.json').write_text(json.dumps({'vocabulary':[[34],[98],[97]]}))
        (self.root/'report').mkdir()
        self.row=dict(id='a',system='xgrammar_ordered',condition='resident',repetition=0,
            status='valid_completion',schema=True,semantic=True,source=str(self.path))
        (self.root/'report/summary.json').write_text(json.dumps([dict(phase='MAIN',manifest={'model':'model'},rows=[self.row])]))
        self.tasks=self.root/'tasks.json';self.tasks.write_text(json.dumps({'tasks':[dict(id='a',reference='a')]}))
        self.addCleanup(patch.stopall);patch.object(api,'COHORT',self.root).start();patch.object(api,'TASKS',self.tasks).start()
        self.cell=api.index()['cells'][0]['cell_id']

    def test_review_persists_without_changing_raw_scores(self):
        before=self.path.read_bytes();d=api.detail(self.cell)
        payload=dict(cell_id=self.cell,raw_result_sha256=d['raw_result_sha256'],decision='fail',note='Wrong source fact')
        api.save_review(payload)
        self.assertEqual(api.index()['cells'][0]['review']['decision'],'fail')
        self.assertEqual(self.path.read_bytes(),before)
        self.assertTrue(api.detail(self.cell)['semantic_score']['passed'])
        self.assertEqual(api.export_reviews()['decisions'][self.cell]['scope'],'semantic only')
        api.save_review(dict(payload,decision='clear'));self.assertIsNone(api.detail(self.cell)['review'])

    def test_stale_review_and_untrusted_paths_rejected(self):
        d=api.detail(self.cell)
        with self.assertRaises(ValueError):api.save_review(dict(cell_id=self.cell,raw_result_sha256='wrong',decision='pass'))
        with self.assertRaises(ValueError):api.detail('../../outside')
        self.row['source']=str(self.root.parent/'escape.json')
        (self.root/'report/summary.json').write_text(json.dumps([dict(phase='MAIN',manifest={'model':'m'},rows=[self.row])]))
        with self.assertRaises(ValueError):api.index()

    def test_full_saved_mask_and_forced_prefix(self):
        d=api.detail(self.cell)
        self.assertEqual([s['kind'] for s in d['token_trace']],['forced','sampled'])
        self.assertEqual(d['token_trace'][1]['mask_step'],0)
        t=api.trace(self.cell,0,0,1)
        self.assertEqual(t['total_allowed'],2);self.assertEqual(t['prefix'],'"')
        self.assertEqual(t['allowed_tokens'][0]['token_id'],0);self.assertEqual(t['next_offset'],1)
        self.record['mask_metrics']['per_step'][0]['mask_packed_sha256']='bad'
        self.path.write_text(json.dumps(self.record))
        with self.assertRaisesRegex(ValueError,'checksum'):api.trace(self.cell,0)
        with self.assertRaises(ValueError):api.trace(self.cell,-1)

    def test_review_bound_to_changed_output(self):
        d=api.detail(self.cell);api.save_review(dict(cell_id=self.cell,raw_result_sha256=d['raw_result_sha256'],decision='pass',note=''))
        self.record['output']='different';self.path.write_text(json.dumps(self.record))
        self.assertIsNone(api.index()['cells'][0]['review'])
        self.assertIsNone(api.detail(self.cell)['review'])

    def make_v2(self):
        root=self.root/'v2';path=root/'raw/main/model/rep-0/evaluations/a.json'
        path.parent.mkdir(parents=True);path.write_bytes(self.path.read_bytes())
        (root/'raw/main/model/vocabulary.json').write_bytes((self.root/'model/vocabulary.json').read_bytes())
        task_path=root/'provenance/experiments/specs/feature_coverage60_candidate/tasks.json'
        task_path.parent.mkdir(parents=True);task_path.write_bytes(self.tasks.read_bytes())
        row=dict(id='a',model='model',system='unconstrained',condition='uncached',repetition=0,
            status='valid_completion',schema_valid=True,raw_result=str(path.relative_to(root)),
            raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),saved_score={'passed':True},
            sweep_score={'passed':False})
        (root/'semantic_sweep.json').write_text(json.dumps(dict(rows=[row],observed=1,scheduled=3,pending=2)))
        patch.object(api,'V2_COHORT',root).start()
        return root,path,row

    def test_v2_snapshot_scores_reviews_and_traces_are_isolated(self):
        root,path,row=self.make_v2()
        old_id=self.cell;index=api.index('v2');cell=index['cells'][0]['cell_id']
        self.assertNotEqual(cell,old_id)
        self.assertEqual(index['pending'],2)
        self.assertEqual(index['cells'][0]['system'],'unconstrained')
        self.assertTrue(index['cells'][0]['semantic_pass']) # Original score, not rescored value.
        d=api.detail(cell,'v2');self.assertEqual(d['reference'],'a')
        self.assertEqual(d['calls'][0]['input_text'],'Prompt')
        self.assertEqual(api.trace(cell,0,cohort='v2')['prefix'],'"')
        api.save_review(dict(cohort='v2',cell_id=cell,raw_result_sha256=d['raw_result_sha256'],decision='fail'))
        self.assertEqual(api.export_reviews('v2')['decisions'][cell]['decision'],'fail')
        self.assertEqual(api.export_reviews()['decisions'],{})
        self.assertEqual(api.index()['cells'][0]['cell_id'],old_id)
        self.assertTrue(api.detail(cell,'v2')['semantic_score']['passed'])
        with self.assertRaises(ValueError):api.detail(cell)
        with self.assertRaises(ValueError):api.detail(old_id,'v2')
        path.write_text('{}')
        with self.assertRaisesRegex(ValueError,'checksum'):api.detail(cell,'v2')

    def test_v2_unknown_cohort_and_escape_rejected(self):
        root,path,row=self.make_v2()
        for value in ('../v2','other',''):
            with self.assertRaises(ValueError):api.index(value)
            with self.assertRaises(ValueError):api.export_reviews(value)
        row['raw_result']='../outside.json'
        (root/'semantic_sweep.json').write_text(json.dumps(dict(rows=[row],observed=1,scheduled=3,pending=2)))
        with self.assertRaisesRegex(ValueError,'source path'):api.index('v2')


if __name__=='__main__':unittest.main()
