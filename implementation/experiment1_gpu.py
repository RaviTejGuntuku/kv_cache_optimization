"""First-attempt Experiment 1 on one resident model; no retries.

pilot: the first 48 cells (12 tasks x four systems, reasoning off).
no-reasoning: all 72 reasoning-off cells in a separately frozen cohort.
full: all 144 cells (six configurations x reasoning on/off), skipping every
reserved cell, including failed/interrupted ones. Generation deadlines start at
the first model call, after compiler/mask setup. End-to-end timing includes setup
but excludes the shared one-time model load. No artificial answer-token cap is
added: baselines use context/deadline; ours uses certified per-hole allowances.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time

from implementation.audit_experiment1_setup import CAPS, ROOT
from implementation.headroom_replay import write_immutable, export_vocabulary
from implementation.run_semantic_tasks import exact_json, parse_json, COMPILER, RUNTIME, COMPILED_SCHEMA_CACHE
from implementation.schema_validation import validator_for

MODEL = 'Qwen/Qwen3-8B'
REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SAMPLING = dict(do_sample=True, temperature=.6, top_p=.95, top_k=20, min_p=None)


def configurations(wave):
    first = [('ours',2,False),('xgrammar',None,False),('llguidance',None,False),('unconstrained',None,False)]
    if wave == 'pilot':
        return first
    off = first + [('ours',0,False),('ours',1,False)]
    if wave == 'no-reasoning':
        return off
    return off + [
        ('ours',mode,True) for mode in (2,0,1)] + [
        (system,None,True) for system in ('xgrammar','llguidance','unconstrained')]


def load_tasks(root=ROOT):
    selection=json.loads((root/'experiments/specs/sequential_mask_comparison/review_selection.json').read_text())['initial']
    found={}
    for collection, directory in [('expanded','expanded_comparison'),('headroom','headroom44_202012')]:
        data=json.loads((root/f'experiments/specs/{directory}/tasks.json').read_text())
        for task in data if isinstance(data,list) else data['tasks']:
            found[collection+'/'+task['id']]=task
    tasks=[found[key] for key in selection]
    if len(tasks)!=12 or len({t['id'] for t in tasks})!=12:
        raise ValueError('Expected twelve distinct Experiment 1 tasks')
    return sorted(tasks,key=lambda t:(t['id']!='S06', CAPS[t['id']], t['id']))


def cell_id(task, configuration):
    system, mode, reasoning=configuration
    return f"{task['id']}__{system}{'' if mode is None else '-mask'+str(mode)}__reasoning-{int(reasoning)}"


def pending_cells(tasks,wave,output):
    # All first-wave tasks precede ablations, not twelve configurations per task.
    configs=configurations(wave)
    for group in (configs[:4],configs[4:]):
        for task in tasks:
            for config in group:
                name=cell_id(task,config)
                if not (output/'attempts'/f'{name}.json').exists() and not (output/'started'/f'{name}.json').exists():
                    yield task,config,name


def instruction(task):
    return task['input']['prompt_or_description']


def baseline_prompt(task):
    prompt=instruction(task)
    schema=json.dumps(task['schema'],ensure_ascii=False,indent=2)
    if schema not in prompt:
        prompt+='\n\nJSON Schema:\n'+schema
    return prompt+'\n\nReturn only the requested JSON document as the final answer.'


def classify_exception(error):
    if isinstance(error,AssertionError) and 'SCHEMA_VIOLATING_SUCCESS' in str(error):
        return 'invalid_output'
    status=getattr(error,'status','')
    if status=='execution_configuration_rejected':return 'execution_configuration_rejection'
    if status=='unsupported_schema':return 'compiler_rejection'
    if status=='context_limit':return 'context_exhaustion'
    if status=='reasoning_incomplete':return 'reasoning_incomplete'
    if 'request_deadline' in str(error):return 'generation_deadline'
    return 'runtime_failure'


def classify_ours(generation):
    result=generation['result']
    if result.get('status')=='success':
        return 'valid_completion' if generation.get('schema_valid') else 'invalid_output'
    code=result.get('code','')
    if code=='CONTEXT_LIMIT_EXCEEDED':return 'context_exhaustion'
    if code=='REASONING_INCOMPLETE':return 'reasoning_incomplete'
    if 'TOKEN_LIMIT' in code or code=='MODEL_OUTPUT_INCOMPLETE':return 'answer_exhaustion'
    if result.get('phase')=='strict_preparation':return 'preparation_failure'
    return 'runtime_failure'


def timed_session_class(backend):
    from implementation.unlimited_session import unlimited_session_class
    class TimedSession(unlimited_session_class(backend)):
        def __init__(self,*args,generation_seconds,**kwargs):
            super().__init__(*args,deadline=float('inf'),**kwargs)
            self.generation_limit=generation_seconds
            self.generation_started=None
        def generate(self,*args,**kwargs):
            if self.generation_started is None:
                self.generation_started=time.monotonic()
                self.deadline=self.generation_started+self.generation_limit
            started=time.monotonic()
            before=len(self.calls)
            try:
                return super().generate(*args,**kwargs)
            except Exception as error:
                if len(self.calls)>before:
                    self.calls[-1].update(finish_reason=getattr(error,'status','runtime_failure'),error=str(error))
                raise
            finally:
                if len(self.calls)>before:
                    self.calls[-1].setdefault('seconds',time.monotonic()-started)
    return TimedSession


def run_attempt(task,config,model,tokenizer,vocabulary,args,backend,session_type):
    system, mode, reasoning=config
    COMPILED_SCHEMA_CACHE.clear()
    start=time.monotonic()
    session=session_type(model,tokenizer,args.model,generation_seconds=CAPS[task['id']],instrument=True)
    session.config.update(SAMPLING)
    backend.seed_phase(args.seed)
    row=dict(id=task['id'],system=system,mask_mode=mode,reasoning=reasoning,seed=args.seed,
             generation_cap_seconds=CAPS[task['id']],schema=task['schema'],original_input=task['input'],
             schema_sha256=hashlib.sha256(exact_json(task['schema']).encode()).hexdigest(),
             status='started',retries=0,calls=session.calls,artifact_cache='cold-per-attempt',
             semantic_score='not_scored')
    holes=None
    try:
        if system=='ours':
            from implementation.sequential_run import prepare_strict_source
            from implementation.sequential_holes import generate_sequential
            from implementation.live_comparison import HoleMasks
            prepared=prepare_strict_source(task['schema'],instruction(task),task['id'])
            row['compilation']={k:v for k,v in prepared['compiled'].items() if k!='artifact'}
            row['schema_compile_seconds']=prepared['compile_seconds']
            if prepared['compiled']['status']!='compiled':
                row['status']='preparation_failure' if prepared['compiled'].get('code') in ('RESOURCE_PROFILE_UNAVAILABLE', 'RESOURCE_CAPACITY_UNAVAILABLE', 'NO_INSTANCE_WITHIN_LIMITS', 'EMPTY_WITHIN_GENERATION_DOMAIN') else 'compiler_rejection'
            elif prepared.get('preparation_error'):
                row.update(status='preparation_failure',detail=prepared['preparation_error'])
            else:
                holes=HoleMasks(vocabulary,tokenizer,model.config.vocab_size)
                row['generation']=generate_sequential(session,prepared,holes,final_budget=None,
                    mask_mode=mode,measure_mass=True,strict=True,reasoning=reasoning,reasoning_budget=None)
                row['status']=classify_ours(row['generation'])
                row['output']=row['generation'].get('output','')
                row['schema_valid']=row['generation'].get('schema_valid')
        else:
            engine=None
            if system=='xgrammar':
                engine=backend.XGrammarEngine(task['schema'],tokenizer,model.config.vocab_size,session.eos)
            elif system=='llguidance':
                engine=backend.LLGuidanceEngine(task['schema'],tokenizer,model.config.vocab_size,session.eos,relaxed=False)
            row['setup_detail']=getattr(engine,'timings',{})
            row['warnings']=getattr(engine,'warnings',[])
            prompt=baseline_prompt(task)
            row['prompt']=prompt
            if reasoning:
                reason=session.reason(prompt,None)
                ids=reason['final_ids']
            else:
                ids=tokenizer.apply_chat_template([dict(role='user',content=prompt)],tokenize=True,
                    add_generation_prompt=True,enable_thinking=False,date_string='09 Nov 2026')
            call=session.generate(ids,None,phase='final',engine=engine)
            complete=call['finish_reason']=='eos'
            output=tokenizer.decode(call['output_ids'][:-1] if complete else call['output_ids'],skip_special_tokens=False)
            row['output']=output
            if not complete:
                row['status']='answer_exhaustion'
            else:
                try:
                    value=parse_json(output)
                    errors=[dict(message=e.message,path=list(e.path),keyword=e.validator)
                            for e in validator_for(task['schema']).iter_errors(value)]
                    row.update(schema_valid=not errors,validation_errors=errors,
                               status='invalid_output' if errors else 'valid_completion')
                except (ValueError,TypeError) as error:
                    row.update(schema_valid=False,status='invalid_output',validation_errors=[str(error)])
    except Exception as error:
        row.update(status=classify_exception(error),error_type=type(error).__name__,error=str(error))
    finally:
        if system!='ours' and 'output' not in row:
            finals=[c for c in session.calls if c['phase']=='final']
            if finals:
                row['partial_output']=tokenizer.decode(finals[-1]['output_ids'],skip_special_tokens=False)
        if row.get('output'):
            try:
                from implementation.semantic_scoring import score
                value=parse_json(row['output'])
                row['semantic_score']=score(task,dict(status='success',value=value))
            except (ValueError,TypeError,KeyError) as error:
                row['semantic_score']=dict(status='not_scored',detail=str(error))
        ended=time.monotonic()
        row['setup_seconds']=(session.generation_started or ended)-start
        row['generation_seconds']=0 if session.generation_started is None else ended-session.generation_started
        row['end_to_end_seconds']=ended-start
        row['calls']=session.calls
        row['work']=session.counters
        row['reasoning_tokens']=sum(len(c['output_ids']) for c in session.calls if c['phase']=='reasoning')
        row['answer_tokens']=sum(len(c['output_ids']) for c in session.calls if c['phase']=='final')
        row['reasoning_seconds']=sum(c.get('seconds',0) for c in session.calls if c['phase']=='reasoning')
        row['answer_seconds']=sum(c.get('seconds',0) for c in session.calls if c['phase']=='final')
        row['generated_tokens']=row['reasoning_tokens']+row['answer_tokens']
        row['peak_context_tokens']=max((len(c['input_ids'])+len(c['output_ids']) for c in session.calls),default=0)
        row['artifact_cache_stats']=COMPILED_SCHEMA_CACHE.info()
        try:
            row['components']=session.measured_components()
        except Exception as error:
            row['component_measurement_error']=str(error)
        if holes is not None:
            try:holes.close()
            except Exception as error:row['cleanup_error']=str(error)
        # Never carry KV or answers across attempts.
        session.cache=None
        session.logits=None
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--wave',choices=('pilot','full','no-reasoning'),default='pilot')
    p.add_argument('--model',default=MODEL)
    p.add_argument('--revision',default=REVISION)
    p.add_argument('--ids',nargs='*')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--source-revision',default=os.environ.get('SCHEMA_SOURCE_REVISION'))
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    tasks=load_tasks()
    if args.ids:tasks=[t for t in tasks if t['id'] in args.ids]
    cells=list(pending_cells(tasks,args.wave,args.output))
    if args.dry_run:
        print(exact_json(dict(cells=[name for _,_,name in cells],count=len(cells))))
        return
    import torch
    import xgrammar
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from benchmarking.grammar_headroom import structured_generation_session as backend
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Requires exactly one visible authorized GPU')
    torch.set_num_threads(8)
    args.output.mkdir(parents=True,exist_ok=True)
    git=args.source_revision or subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    manifest=dict(protocol='experiment1-gpu-v1',model=args.model,revision=args.revision,seed=args.seed,
        caps=CAPS,sampling=SAMPLING,reasoning_tokens=None,answer_tokens=None,retries=0,
        torch_cpu_threads=8,xgrammar_options=dict(strict_mode=False,any_order=False),
        llguidance_options=dict(lenient=False,coerce_one_of=False),
        artifact_cache='cold-per-attempt; compiler cache cleared; strict compilation bypasses cache',
        git_commit=git,gpu=torch.cuda.get_device_name(0),
        compiler_sha256=hashlib.sha256(COMPILER.read_bytes()).hexdigest(),
        runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),
        mask_server_sha256=hashlib.sha256(RUNTIME.with_name('mask-server').read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
            'implementation/experiment1_gpu.py','implementation/sequential_holes.py',
            'implementation/aot_masks.py','implementation/completion_certificate.py',
            'implementation/mask_modes.py','implementation/live_comparison.py',
            'implementation/unlimited_session.py',
            'benchmarking/grammar_headroom/structured_generation_session.py')},
        versions={n:importlib.metadata.version(n) for n in ('torch','transformers','xgrammar','llguidance')},
        timing='generation cap starts at first model call; setup and E2E reported separately; model load excluded')
    manifest_path=args.output/'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())!=manifest:raise ValueError('Run manifest changed; use a new output directory')
    else:write_immutable(manifest_path,manifest)
    if not cells:
        print('All selected attempts already reserved/completed; nothing to run',flush=True);return
    start=time.monotonic()
    tokenizer=AutoTokenizer.from_pretrained(args.model,revision=args.revision)
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,dtype=torch.bfloat16,
        attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    model_load_seconds=time.monotonic()-start
    write_immutable(args.output/'model-load'/f'{time.time_ns()}.json',dict(seconds=model_load_seconds,
        model=args.model,revision=args.revision,gpu=torch.cuda.get_device_name(0),shared_across_attempts=True))
    print(f'Model loaded in {model_load_seconds:.2f}s; {len(cells)} pending attempts',flush=True)
    session_type=timed_session_class(backend)
    probe=session_type(model,tokenizer,args.model,generation_seconds=1)
    vocabulary=args.output/'vocabulary.json'
    info=xgrammar.TokenizerInfo.from_huggingface(tokenizer,vocab_size=model.config.vocab_size,stop_token_ids=list(probe.eos))
    export_vocabulary(info,tokenizer,probe.eos,vocabulary)
    del probe
    for index,(task,config,name) in enumerate(cells):
        print(f'[{index+1}/{len(cells)}] {name}: generation cap {CAPS[task["id"]]}s',flush=True)
        write_immutable(args.output/'started'/f'{name}.json',dict(id=name,config=config,task_id=task['id'],started_at=time.time()))
        row=run_attempt(task,config,model,tokenizer,vocabulary,args,backend,session_type)
        write_immutable(args.output/'attempts'/f'{name}.json',row)
        print(f'  {row["status"]}: setup={row["setup_seconds"]:.2f}s generation={row["generation_seconds"]:.2f}s tokens={row["generated_tokens"]}',flush=True)
        del row
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__':main()
