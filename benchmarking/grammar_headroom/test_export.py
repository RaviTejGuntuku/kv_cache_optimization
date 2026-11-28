import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from transformers import AutoTokenizer
from benchmarking.grammar_headroom.analyze import export,score,classification

class ExportTests(unittest.TestCase):
    def test_scoring(self):
        schema={'type':'object','required':['a'],'properties':{'a':{'type':'integer'}}}
        cases=[('{"a":1}','eos','pass'),('{}','eos','wrong_result'),('{','eos','syntactic_failure'),('```json\n{}\n```','eos','output_contract_failure'),('{"a":1}','length','generation_cut_off'),('{}','deadline','infrastructure_failure'),('NaN','eos','output_contract_failure')]
        for text,finish,expected in cases:self.assertEqual(score(text,finish,schema)[0],expected)

    def test_grammar_hierarchy(self):
        for text,subtype in [('{','json_syntax'),('{}','schema_constraint')]:
            outcome,_,_=score(text,'eos',{'type':'object','required':['a']})
            self.assertEqual(classification(outcome),{'error_category':'grammar_violation','error_subtype':subtype,'grammar_compliance':False})
        self.assertIsNone(classification('infrastructure_failure')['grammar_compliance'])
        self.assertIsNone(classification('generation_cut_off')['grammar_compliance'])
        self.assertTrue(classification('pass')['grammar_compliance'])

    def test_verified_export_and_aliases(self):
        original=json.loads(Path('experiments/specs/grammar_aware_compaction_headroom/cohort.json').read_text())
        tok=AutoTokenizer.from_pretrained(original['model'],revision=original['model_revision'],local_files_only=True)
        output='{"a":[1,true]}'
        ids=tok.encode(output,add_special_tokens=False)
        task={'task_id':'fixture','band':'short','input':'fixture prompt','schema':{'type':'object'},'source_split':'fixture','prompt_tokens':10,'prompt_sha256':'fixture'}
        c={**original,'tasks':[task]}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dest=root/'analysis'
            (root/'manifest.json').write_text(json.dumps({'cohort':c,'settings':{'test':True},'kv_bytes_per_token':144}))
            raw={'task_id':'fixture','task_index':0,'policy':'random','capacity':4096,'seed':17,'run_id':'00-random-4096','finish_reason':'eos','output':output,'output_ids':ids,
                 'steps':[{'step':0,'token_id':None,'retained_kv_bytes':1440,'metadata_bytes':0,'evictions':[]}]+[{'step':i+1,'token_id':t,'retained_kv_bytes':144*(11+i),'metadata_bytes':0,'evictions':[]} for i,t in enumerate(ids)]}
            data=gzip.compress(json.dumps(raw).encode());p=root/'00-random-4096.json.gz';p.write_bytes(data);checksum=p.with_suffix('.gz.sha256');checksum.write_text(hashlib.sha256(data).hexdigest())
            export(root,dest)
            result=json.loads((dest/'latest.json').read_text());runs=result['tasks'][0]['runs']
            self.assertEqual(len(runs),2);self.assertEqual(result['study']['completed_unique_cases'],1)
            self.assertEqual({r['parameters']['context_limit'] for r in runs},{8192,16384})
            trace=json.loads((dest/'00-random-4096.trace.json').read_text())['run']
            self.assertEqual(trace['steps'][-1]['prefix'],output)
            self.assertEqual(trace['steps'][-1]['parse_status'],'complete')
            self.assertIn('array',{p for s in trace['steps'][-1]['spans'] for p in s['production_ids']})
            baseline={**raw,'policy':'full_kv','capacity':None,'run_id':'00-full_kv-0'}
            pointer={'task_id':'fixture','task_index':0,'run_id':'00-h2o-4096','policy':'h2o','capacity':4096,'seed':17,'reused_from':'00-full_kv-0'}
            for value in [baseline,pointer]:
                content=gzip.compress(json.dumps(value).encode());path=root/(value['run_id']+'.json.gz');path.write_bytes(content);path.with_suffix('.gz.sha256').write_text(hashlib.sha256(content).hexdigest())
            export(root,dest);updated=json.loads((dest/'latest.json').read_text())
            self.assertEqual(updated['study']['completed_unique_cases'],2)
            self.assertEqual(updated['study']['reused_unpressured_cases'],1)
            reuse=next(r for r in updated['tasks'][0]['runs'] if r['policy']=='h2o')
            self.assertEqual(reuse['reused_from'],'00-full_kv-0');self.assertIsNone(reuse['peak_hbm_bytes'])
            checksum.write_text('wrong');self.assertRaises(ValueError,export,root,dest)

    def test_prompt_budget_export_with_diagnostics(self):
        original=json.loads(Path('experiments/specs/grammar_aware_compaction_headroom/cohort.json').read_text())
        tok=AutoTokenizer.from_pretrained(original['model'],revision=original['model_revision'],local_files_only=True)
        text='{"a":"bad"}';ids=tok.encode(text,add_special_tokens=False)
        task={'task_id':'fixture','band':'short','source':'SchemaBench','input':'prompt','schema':{'properties':{'a':{'type':'integer'}}},
              'source_split':'fixture','prompt_tokens':10,'prompt_sha256':'fixture'}
        cohort={**original,'tasks':[task],'decode_budgets':[512,2048]}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'manifest.json').write_text(json.dumps({'cohort':cohort,'settings':{'test':True},'kv_bytes_per_token':144}))
            raw={'task_id':'fixture','task_index':0,'policy':'fifo','capacity':522,'seed':0,'run_id':'00-fifo-522',
                 'finish_reason':'eos','output':text,'output_ids':ids,
                 'steps':[{'step':0,'token_id':None,'retained_kv_bytes':1440,'metadata_bytes':0,'evictions':[]}]+[
                     {'step':i+1,'token_id':t,'retained_kv_bytes':144*(11+i),'metadata_bytes':0,'evictions':[]} for i,t in enumerate(ids)]}
            data=gzip.compress(json.dumps(raw).encode());path=root/'00-fifo-522.json.gz';path.write_bytes(data)
            path.with_suffix('.gz.sha256').write_text(hashlib.sha256(data).hexdigest())
            export(root,root/'analysis')
            run=json.loads((root/'analysis/latest.json').read_text())['tasks'][0]['runs'][0]
            self.assertEqual(run['parameters']['decode_budget'],512)
            self.assertEqual(run['outcome'],'wrong_result')
            self.assertEqual(run['source_diagnostics']['diagnostics'][0]['instance_pointer'],'/a')
            trace=json.loads(gzip.decompress((root/'analysis'/run['trace_url']).read_bytes()))['run']
            self.assertEqual(trace['steps'][-1]['prefix'],text)
            export(root,root/'analysis')  # compressed cached export
            latest=root/'analysis/latest.json'
            latest.write_text('{"combined_snapshot":true}')
            payload=export(root,root/'analysis',publish=False)
            self.assertEqual(json.loads(latest.read_text()),{'combined_snapshot':True})
            self.assertEqual(payload['tasks'][0]['runs'][0]['outcome'],'wrong_result')

if __name__=='__main__':unittest.main()
