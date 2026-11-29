"""Native stream + real Session.prefix path, with scripted source-faithful logits."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import torch
from benchmarking.grammar_headroom.structured_generation_session import Session
from implementation.stream_generation import generate_stream, forced_tokens
from implementation.tests.test_sequential_holes import Tokenizer
from implementation.tests.test_finite import COMPILER
from implementation.prepared_schema import PreparedSchema


class StreamTokenizer(Tokenizer):
    def apply_chat_template(self,*args,**kwargs):
        ids=super().apply_chat_template(*args,**kwargs);self.prompt_length=len(ids);return ids


class ScriptedSession:
    prefix=Session.prefix

    def __init__(self,vocabulary,target):
        self.tokenizer=StreamTokenizer();self.vocabulary=vocabulary;self.target=target.encode()
        self.ids=[];self.calls=[];self.cache=None;self.logits=None;self.eos={256}
        self.config={'do_sample':False};self.context=100000;self.prefills=[]
        self.snapshots=[];self.checkpoint=self.snapshots.append;self.progress=lambda *a,**kw:None

    def check(self,n):
        if n>self.context:raise ValueError('CONTEXT_LIMIT_EXCEEDED')

    def forward(self,ids,kind='decode'):
        self.ids.extend(ids)
        if kind=='prefill':self.prefills.append(list(ids))
        produced=b''.join(self.vocabulary[i] for i in self.ids[self.tokenizer.prompt_length:])
        if not self.target.startswith(produced):raise AssertionError((produced,self.target))
        remaining=self.target[len(produced):]
        candidates=[(len(v),i) for i,v in enumerate(self.vocabulary) if v and remaining.startswith(v)]
        preferred=max(candidates)[1] if candidates else 256
        self.logits=torch.zeros(len(self.vocabulary));self.logits[preferred]=10.

    def sync(self):pass


class StreamGenerationTests(unittest.TestCase):
    def run_schema(self,schema,target,extra=(),budget=256):
        vocab=[bytes([b]) for b in range(256)]+[b'']+list(extra)
        session=ScriptedSession(vocab,target)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'source.json';p.write_text(json.dumps(schema))
            r=subprocess.run([str(COMPILER),str(p),str(budget)],capture_output=True,text=True)
            compiled=json.loads(r.stdout);self.assertEqual(compiled['status'],'compiled',compiled)
            artifact=root/'artifact.json';artifact.write_text(json.dumps(compiled['artifact']))
            events=[]
            result=generate_stream(session,artifact,dict(task='Extract supplied facts',
                source='SOURCE TEXT',schema=schema),vocab,observer=events.append)
            self.assertEqual(events,['generator_ready','generation_done','validation_start','validation_done'])
        self.assertEqual(result['result']['status'],'success',result)
        self.assertEqual(result['output'],target)
        self.assertTrue(result['schema_valid'])
        self.assertEqual(len(session.tokenizer.templates),1)
        self.assertEqual(len(session.calls),1)
        self.assertEqual(result['retries'],0)
        return result,session

    def test_token_spans_value_and_deterministic_structure(self):
        schema={'type':'object','properties':{'a':{'type':'string','pattern':'^[ab]$'},
            'z':{'const':7}},'required':['a','z'],'additionalProperties':False}
        result,session=self.run_schema(schema,'{"a":"b","z":7}',[b'"b","z":7}'])
        self.assertEqual(result['sampled_tokens'],1)
        self.assertEqual(result['calls'][0]['sampled_ids'],[257])
        self.assertEqual(result['mask_metrics']['steps'],1)
        self.assertEqual(result['mask_metrics']['argmax_blocked_steps'],0)

    def test_whitespace_value_token_preserves_model_preference(self):
        schema={'type':'object','properties':{'a':{'type':'string','pattern':'^[ab]$'},
            'z':{'const':7}},'required':['a','z'],'additionalProperties':False}
        result,_=self.run_schema(schema,'{"a": "b","z":7}',[b' "b","z":7}'])
        self.assertEqual(result['calls'][0]['sampled_ids'],[257])
        self.assertEqual(result['mask_metrics']['argmax_blocked_steps'],0)

    def test_variable_string_prefix_is_sampled_as_complete_lexeme(self):
        schema={'type':'string','pattern':'^INSP-[A-Z0-9]{4}$'}
        result,_=self.run_schema(schema,'"INSP-A1B2"',[b'"INSP-A1B2"'])
        self.assertEqual(result['calls'][0]['sampled_ids'],[257])
        self.assertEqual(result['calls'][0]['forced_spans'],[])
        self.assertEqual(result['mask_metrics']['argmax_blocked_steps'],0)

    def test_optional_presence_and_incremental_list(self):
        schema={'type':'object','properties':{'a':{'type':'array','items':{'type':'boolean'},
            'minItems':1,'maxItems':3},'z':{'type':'boolean'}},'required':['a'],
            'additionalProperties':False}
        self.run_schema(schema,'{"a":[true,false],"z":true}')
        self.run_schema(schema,'{"a":[false]}')

    def test_utf8_byte_shards_without_replacement_characters(self):
        self.run_schema({'type':'string','minLength':1,'maxLength':2},'"é"')

    def test_fully_deterministic_document_has_no_sampled_mass(self):
        result,session=self.run_schema({'const':{'x':True}},'{"x":true}')
        self.assertEqual(result['sampled_tokens'],0)
        self.assertFalse(result['calls'][0]['model_call_started'])
        self.assertEqual(session.prefills,[])
        self.assertEqual(result['mask_metrics']['steps'],0)
        self.assertEqual(result['calls'][0]['finish_reason'],'runtime_complete')

    def test_interruption_preserves_partial_wire_and_mask_evidence(self):
        from benchmarking.grammar_headroom.structured_generation_session import StopRequest
        class Interrupted(ScriptedSession):
            def forward(self, ids, kind='decode'):
                if kind=='decode':
                    raise StopRequest('incomplete','request_deadline')
                super().forward(ids,kind)
        vocabulary=[bytes([b]) for b in range(256)]+[b'']
        session=Interrupted(vocabulary,'"ab"')
        events=[]
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'schema.json';source.write_text(json.dumps(
                {'type':'string','pattern':'^[ab]{2}$'}))
            compiled=json.loads(subprocess.check_output([str(COMPILER),str(source),'64']))
            artifact=Path(tmp)/'artifact.json';artifact.write_text(json.dumps(compiled['artifact']))
            with self.assertRaisesRegex(StopRequest,'request_deadline'):
                generate_stream(session,artifact,dict(task='Extract ab',schema={}),vocabulary,
                                observer=events.append)
        call=session.calls[0]
        self.assertEqual(call['finish_reason'],'incomplete')
        self.assertEqual(bytes.fromhex(call['output_bytes_hex']),b'"')
        self.assertEqual(call['sampled_tokens'],1)
        self.assertEqual(call['mask_metrics']['steps'],1)
        self.assertIn('removed_mass',call['mask_metrics']['per_step'][0])
        self.assertEqual(events,['generator_ready','generation_done'])

    def test_periodic_checkpoint_retains_detached_diagnostics(self):
        result,session=self.run_schema({'type':'string','pattern':'^[ab]{130}$'},'"'+'a'*130+'"')
        self.assertEqual([s['checkpoint_kind'] for s in session.snapshots],['periodic','end'])
        first,last=session.snapshots
        self.assertEqual(first['sampled_tokens'],128)
        self.assertEqual(first['mask_metrics']['steps'],128)
        self.assertEqual(last['sampled_tokens'],132)
        self.assertEqual(len(first['sampled_ids']),128)
        self.assertEqual(bytes.fromhex(first['output_bytes_hex']),b'"'+b'a'*127)
        self.assertIn('checkpoint_seconds',result['calls'][0])

    def test_forced_partial_utf8_uses_exact_fallback(self):
        vocab=[bytes([i]) for i in range(256)]
        self.assertEqual(forced_tokens(b'\xc3',Tokenizer(),vocab,dict(zip(range(256),range(256)))),[195])

    def test_prepared_and_disk_loaded_entrypoint(self):
        vocabulary=[bytes([b]) for b in range(256)]+[b'']
        tokenizer=StreamTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);vocab=root/'vocab.json'
            vocab.write_text(json.dumps({'vocabulary':[[b] for b in range(256)]+['EOS'],'eos_id':256}))
            bundle=root/'bundle.json'
            with PreparedSchema.prepare({'type':'string','pattern':'^[ab]$'},
                    vocab,tokenizer,257,measure_mass=False) as prepared:
                session=ScriptedSession(vocabulary,'"b"');session.tokenizer=tokenizer
                result=prepared.generate_stream(session,'Extract b')
                self.assertEqual(result['output'],'"b"')
                self.assertFalse(result['artifact_reuse']['native_mask_registry_reused'])
                prepared.save(bundle)
            with PreparedSchema.load(bundle,vocab,tokenizer,257) as loaded:
                session=ScriptedSession(vocabulary,'"a"');session.tokenizer=tokenizer
                self.assertEqual(loaded.generate_stream(session,'Extract a')['output'],'"a"')


if __name__=='__main__':unittest.main()
