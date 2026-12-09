"""Bounded production-mask adversaries; CPU execution with pinned real tokenizers."""
import argparse,json,signal,tempfile,time,hashlib
from pathlib import Path
import torch
import xgrammar as xgr
from transformers import AutoTokenizer,AutoConfig
from implementation.context_admission import ContextAdmissionError
from implementation.headroom_replay import export_vocabulary,write_immutable
from implementation.prepared_schema import PreparedSchema
from implementation.prompt_template_bundle import load_template_bundle
from implementation.prompt_model_catalog import PINS
from experiments.analysis.schemamason_adversarial_termination import AdversarialSelector,OVERFLOWS,TIMEOUT
from implementation.resident_experiment import instruction

SCHEMAS=[
 ('string',{'type':'string','minLength':1,'maxLength':12}),
 ('unicode-pattern',{'type':'string','pattern':'^[a-zé雪]{1,5}$','maxLength':5}),
 ('integer',{'type':'integer','minimum':-12,'maximum':12}),
 ('decimal',{'type':'number','minimum':-2,'maximum':2,'multipleOf':0.25}),
 ('string-enum',{'enum':['a','aaaa','雪',' whitespace ']}),
 ('mixed-enum',{'enum':[False,None,0,'0']}),
 ('scalar-list',{'type':'array','items':{'type':'string','maxLength':3},'minItems':1,'maxItems':3}),
 ('unique-list',{'type':'array','items':{'enum':['a','b','c']},'uniqueItems':True,'minItems':1,'maxItems':3}),
 ('tuple',{'type':'array','prefixItems':[{'type':'string','maxLength':2},{'type':'integer','minimum':0,'maximum':2}],'items':False,'minItems':2,'maxItems':2}),
 ('contains',{'type':'array','items':{'enum':[0,1,2]},'contains':{'const':1},'minContains':1,'maxContains':2,'minItems':1,'maxItems':3}),
 ('optional-fields',{'type':'object','properties':{'x':{'type':'string','maxLength':3},'y':{'type':['integer','null'],'minimum':0,'maximum':2}},'additionalProperties':False}),
 ('required-unicode-path',{'type':'object','properties':{'雪/~':{'type':'string','maxLength':3}},'required':['雪/~'],'additionalProperties':False}),
 ('open-map',{'type':'object','additionalProperties':{'type':'string','maxLength':2},'maxProperties':2}),
 ('pattern-map',{'type':'object','patternProperties':{'^[ab]$':{'type':'integer','minimum':0,'maximum':1}},'additionalProperties':False,'maxProperties':2}),
 ('nested-records',{'type':'array','items':{'type':'object','properties':{'x':{'type':'string','maxLength':2}},'required':['x'],'additionalProperties':False},'minItems':1,'maxItems':2}),
 ('disjoint-branches',{'anyOf':[{'type':'string','maxLength':3},{'type':'integer','minimum':0,'maximum':2}]}),
]

class Selector(AdversarialSelector):
    def __init__(self,tok,vocab,context,model,strategy):
        super().__init__(tok,vocab,context);self.model_id=model
        if strategy=='whitespace':
            self.logits=torch.tensor([100. if bytes(v) in (b' ',b'\n',b'\t') else 10. if len(v)==1 else 0. for v in vocab])
        elif strategy=='long-tokens':self.logits=torch.tensor([float(len(v)) for v in vocab])
        elif strategy=='random-rank':self.logits=torch.rand(len(vocab),generator=torch.Generator().manual_seed(0))
        for token in self.eos:self.logits[token]=-1e9


def timed_out(*_):raise TimeoutError('observation cutoff; incomplete, not successful termination')

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--model',action='append',choices=list(PINS));a=p.parse_args();a.output.mkdir(exist_ok=False)
    torch.set_num_threads(1);signal.signal(signal.SIGALRM,timed_out)
    bundle=load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json')
    policy=dict(max_value_bytes=64,max_items=3,max_properties=3,max_key_bytes=8)
    models=a.model or ['mistralai/Mistral-7B-Instruct-v0.3','mistralai/Mistral-Nemo-Instruct-2407']
    strategies=['extension','whitespace','long-tokens','random-rank'];rows=[]
    write_immutable(a.output/'manifest.json',dict(models={m:PINS[m] for m in models},schemas=SCHEMAS,
        strategies=strategies,seed=0,policy=policy,template_sha256=bundle.sha256,
        per_case_observation_cutoff_seconds=90,scope='development stress fixtures, not semantic benchmark or proof',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    with tempfile.TemporaryDirectory() as td:
        for model in models:
            tok=AutoTokenizer.from_pretrained(model,revision=PINS[model],local_files_only=True)
            context=AutoConfig.from_pretrained(model,revision=PINS[model],local_files_only=True).max_position_embeddings
            info=xgr.TokenizerInfo.from_huggingface(tok,vocab_size=len(tok),stop_token_ids=[tok.eos_token_id])
            path=Path(td)/(model.split('/')[-1]+'-vocabulary.json');export_vocabulary(info,tok,{tok.eos_token_id},path);vocab=json.loads(path.read_text())['vocabulary']
            for name,schema in SCHEMAS:
                print('PREPARE',model,name,flush=True);handle=None
                try:
                    signal.alarm(90)
                    handle=PreparedSchema.prepare(schema,path,tok,len(vocab),completion_policy=policy,measure_mass=False)
                except Exception as error:
                    row=dict(model=model,case=name,status='preparation_failed',error=repr(error));rows.append(row)
                    write_immutable(a.output/f'{len(rows):04}.json',row)
                finally:signal.alarm(0)
                if handle is None:continue
                try:
                    for strategy in strategies:
                        session=Selector(tok,vocab,context,model,strategy);start=time.monotonic()
                        row=dict(model=model,case=name,strategy=strategy,context_limit=context)
                        try:
                            signal.alarm(90)
                            result=handle.generate_semantic(session,'Return a value satisfying the declared schema.',
                                task_id=name,schema_context='omit',template_bundle=bundle,context_mode='preserve')
                            if not result['schema_valid']:raise AssertionError('invalid completed document')
                            row.update(status='valid_termination',output=result['output'],certificate=result['context_certificate'],
                                trace=result['trace'])
                        except ContextAdmissionError as error:
                            row.update(status='aot_rejection',certificate=error.certificate)
                            assert not session.calls
                        except Exception as error:row.update(status='execution_failure',error=repr(error))
                        finally:signal.alarm(0)
                        row.update(seconds=time.monotonic()-start,selector_calls=len(session.calls),
                            selected_tokens=sum(len(c['output_ids']) for c in session.calls),calls=session.calls)
                        rows.append(row);write_immutable(a.output/f'{len(rows):04}.json',row)
                        print('DONE',model,name,strategy,row['status'],row['selected_tokens'],flush=True)
                finally:handle.close()
            # Original context-exhaustion/timeout configurations, original policy.
            tasks=json.loads(Path('experiments/specs/revised_semantic60/tasks.json').read_text())['tasks']
            for task in (t for t in tasks if t['id'] in OVERFLOWS+[TIMEOUT]):
                row=dict(model=model,case=task['id'],cohort='original-failures',context_limit=context)
                try:
                    signal.alarm(90)
                    with PreparedSchema.prepare(task['schema'],path,tok,len(vocab),completion_policy={'max_value_bytes':4096},measure_mass=False) as h:
                        cert=h.preflight_context(instruction(task),context_limit=context,mode='preserve',model_id=model,template_bundle=bundle)
                        row.update(status='admitted_not_executed',certificate=cert)
                except ContextAdmissionError as e:row.update(status='aot_rejection',certificate=e.certificate)
                except Exception as e:row.update(status='preparation_failed',error=repr(e))
                finally:signal.alarm(0)
                rows.append(row);write_immutable(a.output/f'{len(rows):04}.json',row)
                print('ORIGINAL',model,task['id'],row['status'],flush=True)
    from collections import Counter
    write_immutable(a.output/'summary.json',dict(counts=dict(Counter(r['status'] for r in rows)),rows=len(rows),universal_proof=False))

if __name__=='__main__':main()
