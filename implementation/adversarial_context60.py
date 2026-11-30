"""CPU adversarial completion through the current short-question/AOT backend.

No model weights or inference. Production bounds remain unchanged. Observation
cutoffs are incomplete test executions, never admission refusals or success.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time
from unittest.mock import patch

import torch
from implementation import feature60_experiment as feature
from implementation import resident_experiment as resident
from implementation.completion_control import terminates
from implementation.context_admission import ContextAdmissionError
from implementation.prepared_schema import PreparedSchema
from implementation.prompt_model_catalog import pinned_revision
from implementation.run_semantic_tasks import COMPILER,RUNTIME

POLICY=dict(max_value_bytes=4096,max_items=16,max_properties=16,max_key_bytes=128,max_recursive_calls=128,max_json_depth=3)
MODELS={'qwen8':'Qwen/Qwen3-8B','qwen14':'Qwen/Qwen3-14B','mistral7':'mistralai/Mistral-7B-Instruct-v0.3','nemo12':'mistralai/Mistral-Nemo-Instruct-2407'}
VOCAB_ROOT=Path('experiments/results/20261130_short_context60_comparison/main')


class ObservationLimit(RuntimeError):pass


def choose_resistant(allowed,wire,vocabulary,eos,rng):
    """Uniform random nonterminating choice; inspect randomized allowed order lazily."""
    if not allowed:raise AssertionError('EMPTY_ALLOWED_MASK')
    order=list(allowed);rng.shuffle(order)
    for token in order:
        if not terminates(wire,token,vocabulary[token],eos,{'kind':'VALUE'}):
            return token,False
    return min(allowed),True


class ResistantSession:
    def __init__(self,tokenizer,vocabulary,eos,context,model_id='',seed=0,seconds=120):
        self.tokenizer=tokenizer;self.vocabulary=vocabulary;self.eos={eos};self.eos_id=eos
        self.context=context;self.model_id=model_id;self.rng=random.Random(seed)
        self.ids=[];self.calls=[];self.cache=None;self.config={'do_sample':False}
        self.deadline=time.monotonic()+seconds;self.forced_closures=0;self.steps=0

    def generate(self,ids,budget,*,phase,engine):
        call=dict(input_ids=list(ids),output_ids=[],finish_reason=None,phase=phase)
        self.calls.append(call);wire=b''
        for _ in range(budget):
            if time.monotonic()>=self.deadline:raise ObservationLimit('CPU_EXECUTION_OBSERVATION_LIMIT')
            if len(ids)+len(call['output_ids'])+1>=self.context:raise AssertionError('CONTEXT_BOUND_VIOLATION')
            logits=torch.zeros(len(self.vocabulary))
            engine.mask(logits)
            allowed=torch.isfinite(logits).nonzero(as_tuple=True)[0].tolist()
            token,forced=choose_resistant(allowed,wire,self.vocabulary,self.eos_id,self.rng)
            engine.accept(token);call['output_ids'].append(token);self.steps+=1
            self.forced_closures+=int(forced)
            if token==self.eos_id:
                call['finish_reason']='eos';self.ids=list(ids)+call['output_ids'][:-1]
                return call
            wire+=self.vocabulary[token]
        raise AssertionError('CERTIFIED_ANSWER_ALLOWANCE_EXHAUSTED')


def immutable(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,indent=2,default=str)


def context_probe(handle,task,tokenizer,vocabulary,eos,model,window):
    session=ResistantSession(tokenizer,vocabulary,eos,window,model)
    with patch('implementation.semantic_question_generation.RuntimeSession',side_effect=AssertionError('NATIVE_STARTED_BEFORE_EXPECTED_REFUSAL')) as native:
        try:
            handle.generate_semantic(session,resident.instruction(task),task_id=task['id'],context_mode='independent',schema_context='omit')
        except ContextAdmissionError as error:
            native.assert_not_called();assert not session.calls
            return dict(status='expected_pre_generation_refusal',certificate=error.certificate,native_started=False,selector_calls=0)
        raise AssertionError('CONTEXT_BOUNDARY_NOT_REJECTED')


def run_task(handle,task,tokenizer,vocabulary,eos,model,native_window,seconds,seed):
    instruction=resident.instruction(task)
    opts=dict(mode='independent',model_id=model,schema_context='omit')
    try:cert=handle.preflight_context(instruction,context_limit=1,**opts)
    except ContextAdmissionError as error:cert=error.certificate
    bound=cert['required_context_tokens'];records=[]
    for label,window in [('below_bound',bound-1),('exact_bound',bound)]:
        if window<1:
            records.append(dict(setting=label,status='not_applicable_zero_hole_bound',context=window));continue
        records.append(dict(setting=label,context=window,**context_probe(handle,task,tokenizer,vocabulary,eos,model,window)))
    try:
        native=handle.preflight_context(instruction,context_limit=native_window,**opts)
        records.append(dict(setting='native_window',context=native_window,status='admitted',certificate=native))
    except ContextAdmissionError:
        records.append(dict(setting='native_window',context=native_window,**context_probe(handle,task,tokenizer,vocabulary,eos,model,native_window)))
    # Smallest admitted window tests the tightest certificate, independent of the
    # physical model window. A CPU selector has no model context-memory allocation.
    session=ResistantSession(tokenizer,vocabulary,eos,bound+1,model,seed,seconds)
    started=time.monotonic()
    row=dict(setting='above_bound',context=bound+1,native_window=native_window,
             synthetic_window=bound+1>native_window,observation_seconds=seconds)
    try:
        result=handle.generate_semantic(session,instruction,task_id=task['id'],context_mode='independent',schema_context='omit')
        status='valid_completion' if result.get('schema_valid') and result.get('result',{}).get('status')=='success' else 'invalid_or_incomplete_output'
        assert result['retries']==0
        row.update(status=status,output=result.get('output'),schema_valid=result.get('schema_valid'),result=result.get('result'),
            certificate=result.get('context_certificate'),trace=[{k:t.get(k) for k in ('decision','input_tokens','hole_token_allowance','wire')} for t in result.get('trace',[])])
    except ObservationLimit as error:row.update(status='observed_incomplete',error=str(error))
    except Exception as error:row.update(status='contract_or_execution_failure',error=repr(error))
    row.update(seconds=time.monotonic()-started,selector_calls=len(session.calls),generated_tokens=session.steps,forced_closing_steps=session.forced_closures)
    row['last_call']=dict(input_tokens=len(session.calls[-1]['input_ids']),output_tokens=len(session.calls[-1]['output_ids'])) if session.calls else None
    records.append(row)
    return dict(id=task['id'],required_context_tokens=bound,records=records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--ids');p.add_argument('--seconds',type=float,default=120);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--max-value-bytes',type=int,default=4096,
                   help='Explicit execution policy; recorded in the immutable manifest')
    a=p.parse_args();torch.set_num_threads(1)
    if a.seconds<=0:p.error('Positive observation duration required')
    from implementation.completion_certificate import policy_values
    policy=policy_values({**POLICY,'max_value_bytes':a.max_value_bytes})
    from transformers import AutoTokenizer,AutoConfig
    model=MODELS[a.model];revision=pinned_revision(model)
    tokenizer=AutoTokenizer.from_pretrained(model,revision=revision,local_files_only=True)
    config=AutoConfig.from_pretrained(model,revision=revision,local_files_only=True)
    vocab_path=VOCAB_ROOT/a.model/'vocabulary.json';raw=json.loads(vocab_path.read_text())
    vocabulary=[v.encode() if isinstance(v,str) else bytes(v) for v in raw['vocabulary']]
    tasks=feature.selected_tasks(ids=a.ids)
    manifest=dict(protocol='adversarial-context60-v1',model=model,revision=revision,task_ids=[t['id'] for t in tasks],policy=policy,
        context_mode='independent',schema_context='omit',mask_mode=2,weights_loaded=False,retries=0,seed=a.seed,
        observation_seconds=a.seconds,native_window=config.max_position_embeddings,
        compiler_sha256=hashlib.sha256(COMPILER.read_bytes()).hexdigest(),runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),
        vocabulary_sha256=hashlib.sha256(vocab_path.read_bytes()).hexdigest(),task_manifest_sha256=feature.TASK_SHA,
        source_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if not (a.output/'manifest.json').exists():immutable(a.output/'manifest.json',manifest)
    else:
        old=json.loads((a.output/'manifest.json').read_text())
        for k in ('model','task_ids','policy','seed','observation_seconds','compiler_sha256','runtime_sha256','vocabulary_sha256','runner_sha256'):
            if old[k]!=manifest[k]:raise ValueError('IMMUTABLE_RUN_CONFIGURATION_CHANGED: '+k)
    for index,task in enumerate(tasks):
        target=a.output/'tasks'/f'{task["id"]}.json'
        if target.exists():continue
        reservation=a.output/'started'/f'{task["id"]}.json'
        if reservation.exists():
            immutable(target,dict(id=task['id'],status='interrupted_no_retry'));continue
        immutable(reservation,dict(started_at=time.time()))
        print('PREPARE',index+1,len(tasks),task['id'],flush=True);start=time.monotonic();handle=None
        try:
            handle=PreparedSchema.prepare(task['schema'],vocab_path,tokenizer,len(vocabulary),completion_policy=policy,mask_mode=2,measure_mass=False)
            prepared=time.monotonic()-start
            print('EXECUTE',task['id'],'prepare_seconds',round(prepared,2),flush=True)
            row=run_task(handle,task,tokenizer,vocabulary,raw['eos_id'],model,config.max_position_embeddings,a.seconds,a.seed)
            row['prepare_seconds']=prepared
        except Exception as error:
            row=dict(id=task['id'],status='preparation_or_harness_failure' if handle is None else 'contract_or_execution_failure',error=repr(error),seconds=time.monotonic()-start)
        finally:
            if handle is not None:handle.close()
        immutable(target,row)
        print('DONE',task['id'],[(r['setting'],r['status']) for r in row.get('records',[])],row.get('status',''),flush=True)
    print('COMPLETE',len(tasks),flush=True)

if __name__=='__main__':main()
