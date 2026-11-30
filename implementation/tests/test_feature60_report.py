import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from experiments.analysis.feature60_report import build,summarize


class FeatureReportTests(unittest.TestCase):
    def fixture(self,root):
        d=root/'model';d.mkdir();(d/'manifest.json').write_text(json.dumps(dict(protocol='feature60-v1',model='m',tasks=['a','b'],systems=['ours','xgrammar_ordered'],repetitions=1)))
        p=d/'rep-0/evaluations';p.mkdir(parents=True)
        return d,p

    def test_separate_cache_denominators_and_excluded_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);d,p=self.fixture(root)
            r=dict(id='a',model='m',system='ours',condition='cold',repetition=0,status='valid_completion',schema_valid=True,semantic_score=dict(passed=False),timing=dict(output_latency_seconds=3,resident_request_seconds=2,schema_preparation_seconds=1,total_with_validation_seconds=99),output='<script>x</script>')
            path=p/'a.json';path.write_text(json.dumps(r))
            report=summarize(d);g=report['groups'][0]
            self.assertEqual((g['observed'],g['pending'],g['joint_pass'],g['semantic_fail']),(1,1,0,1))
            self.assertEqual(g['timing']['output_latency_seconds'],dict(mean=3,n=1))
            self.assertEqual(report['groups'][1]['observed'],0)
            (d/'source_review.json').write_text(json.dumps(dict(decisions=[dict(task_id='a',decision='pass',raw_result_sha256=hashlib.sha256(path.read_bytes()).hexdigest())])))
            g=summarize(d)['groups'][0];self.assertEqual(g['reviewed_pass'],1);self.assertEqual(g['semantic_pass'],0)
            build(root);html=''.join(f.read_text() for f in (root/'report').glob('*.html'))
            self.assertNotIn('<script>x</script>',html);self.assertIn('&lt;script&gt;',html)

    def test_rejections_not_zero_latency_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            d,p=self.fixture(Path(tmp))
            (p/'a.json').write_text(json.dumps(dict(id='a',model='m',system='ours',condition='cold',repetition=0,status='compiler_rejection',timing=dict(output_latency_seconds=0))))
            g=summarize(d)['groups'][0]
            self.assertEqual(g['outcomes'],{'compiler_rejection':1});self.assertEqual(g['timing']['output_latency_seconds']['n'],0)
            self.assertEqual(g['semantic_unknown'],1)

    def test_no_synced_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.assertEqual(build(root),[])
            self.assertIn('No experiment manifests synced',(root/'report/index.html').read_text())

    def test_compact_masks_and_exact_pairing(self):
        from experiments.analysis.feature60_report import mask_aggregates,paired_latency
        self.assertEqual(mask_aggregates(dict(steps=2,removed_mass_sum=.3,per_step=[{'mask':'large'}])),dict(steps=2,removed_mass_sum=.3))
        base=dict(id='a',system='ours',condition='cold',repetition=0,status='valid_completion',schema=True,timing={'output_latency_seconds':2})
        rows=[base,{**base,'system':'xgrammar_ordered','timing':{'output_latency_seconds':3}},
              {**base,'id':'only_ours','timing':{'output_latency_seconds':100}},
              {**base,'condition':'resident'},
              {**base,'system':'xgrammar_ordered','condition':'resident','schema':False}]
        result=paired_latency(rows)
        self.assertEqual(result[0]['paired_cells'],1)
        self.assertEqual(result[0]['ours_mean'],2)
        self.assertEqual(result[0]['ours_faster'],1)
        self.assertEqual(result[1]['paired_cells'],0)
        self.assertIsNone(result[1]['ours_mean'])

    def test_pilot_main_remain_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for phase in ['pilot','main']:
                (root/phase).mkdir();self.fixture(root/phase)
            reports=build(root)
            self.assertEqual({r['phase'] for r in reports},{'PILOT','MAIN'})
            self.assertEqual(len(reports),2)

    def test_token_pairing_missing_is_not_zero(self):
        from experiments.analysis.feature60_report import token_counts,paired_tokens
        self.assertEqual(token_counts({'sampled_tokens':0})['sampled_tokens'],0)
        self.assertIsNone(token_counts({})['sampled_tokens'])
        self.assertIsNone(token_counts({'sampled_tokens':True})['sampled_tokens'])
        base=dict(id='a',system='ours',condition='cold',repetition=0,status='valid_completion',schema=True,
                  tokens=token_counts(dict(sampled_tokens=10,inserted_tokens=0,generated_tokens=10)))
        x={**base,'system':'xgrammar_ordered','tokens':token_counts(dict(sampled_tokens=20,inserted_tokens=30,generated_tokens=50))}
        result=paired_tokens([base,x,{**base,'id':'only_ours'},
            {**base,'id':'missing','tokens':token_counts({})},{**x,'id':'missing'}])[0]
        self.assertEqual(result['paired_cells'],1)
        self.assertEqual(result['sampled_reduction_percent'],50)
        self.assertEqual(result['metrics']['xgrammar']['inserted_tokens']['total'],30)
        self.assertEqual(result['metrics']['ours']['sampled_tokens']['total'],10)
        self.assertEqual(paired_tokens([base,{**x,'schema':False}])[0]['paired_cells'],0)
