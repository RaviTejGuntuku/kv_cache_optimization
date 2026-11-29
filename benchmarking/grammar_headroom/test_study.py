import hashlib
import json
from pathlib import Path
import unittest
import gzip
import tempfile
from benchmarking.grammar_headroom.assess_pilot import assess
from jsonschema.validators import validator_for
from benchmarking.grammar_headroom.run import build_schedule
from benchmarking.grammar_headroom.prepare_study import digest

ROOT=Path('experiments/specs/grammar_aware_compaction_headroom/schema-json-study')

class StudyTests(unittest.TestCase):
    def test_pilot_timeout_is_not_completion_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for model in ['Qwen3-4B','Qwen3-8B','Qwen3-14B']:
                folder=root/model;folder.mkdir()
                (folder/'manifest.json').write_text('{"cohort":{}}')
                (folder/'smoke.json').write_text('{"passed":true}')
                for i in range(2):
                    for policy in ['full_kv','fifo','h2o']:
                        raw={'run_id':f'{i}-{policy}','task_index':i,'policy':policy,
                             'finish_reason':'deadline' if i==1 and policy=='fifo' else 'eos',
                             'elapsed_seconds':180,'output_ids':[1],
                             'steps':[{'token_id':None,'evictions':[]},{'token_id':1,'evictions':[{}]}]}
                        p=folder/(raw['run_id']+'.json.gz');data=gzip.compress(json.dumps(raw).encode())
                        p.write_bytes(data);p.with_suffix('.gz.sha256').write_text(hashlib.sha256(data).hexdigest())
            result=assess(root)
            self.assertTrue(result['functionality_passed'])
            self.assertFalse(result['all_outputs_completed'])
            self.assertEqual(len(result['interruptions']),3)
            self.assertEqual(result['core_compute_seconds_estimate'],3*(2*900+6*(180+2*(420+180))))

    def test_pinned_manifest_and_witnesses(self):
        study=json.loads((ROOT/'study.json').read_text())
        self.assertEqual(len(study['tasks']),12)
        self.assertEqual(sum(t['cohort']=='core' for t in study['tasks']),8)
        self.assertEqual({t['source'] for t in study['tasks']},{'JSONSchemaBench','SchemaBench'})
        for t in study['tasks']:
            validator_for(t['schema']).check_schema(t['schema'])
            validator_for(t['schema'])(t['schema']).validate(t['witness'])
            self.assertEqual(digest(t['schema']),t['schema_sha256'])
            if t.get('verification_schema'):validator_for(t['verification_schema'])(t['verification_schema']).validate(t['witness'])
            if t['band']=='long':self.assertGreater(t['witness_tokens'],2048)
            if t['band']=='medium':self.assertTrue(512<t['witness_tokens']<=2048)
        for model in study['models']:
            self.assertEqual(len(model['model_revision']),40)
            cohort=json.loads((ROOT/(model['model'].split('/')[-1]+'.json')).read_text())
            self.assertIsNone(cohort['max_new_tokens'])
            for t in cohort['tasks']:
                self.assertEqual(t['prompt_tokens'],len(t['input_ids']))
                self.assertEqual(t['prompt_sha256'],digest(t['input_ids']))
                self.assertLess(t['prompt_tokens']+t['witness_tokens'],32768)
                self.assertIn('<think>\n\n</think>',t['input'])
    def test_capacities_depend_on_each_prompt(self):
        c={'tasks':[{'prompt_tokens':10},{'prompt_tokens':1000}],'decode_budgets':[512,2048],'policies':['fifo','h2o']}
        schedule=build_schedule(c)
        self.assertEqual(len(schedule),10)
        for i,task,p,cap in schedule:
            if p=='full_kv':self.assertIsNone(cap)
            else:self.assertIn(cap,[task['prompt_tokens']+512,task['prompt_tokens']+2048])
        self.assertEqual(sum(p=='full_kv' for _,_,p,_ in schedule),2)

if __name__=='__main__':unittest.main()
