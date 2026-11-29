"""Local streamed API references with durable attempts and shared task scoring."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import time
import httpx
from benchmarking.grammar_headroom.journal import Journal, atomic_json, condition_id
from benchmarking.grammar_headroom.stream_analyze import analyze

MODELS={'openai':'gpt-5.4-mini-2026-03-17','anthropic':'claude-haiku-5-5'}


def request(provider,prompt):
    common=dict(model=MODELS[provider],stream=True)
    if provider=='openai':
        return dict(common,input=[dict(role='user',content=prompt)],reasoning={'effort':'none'},temperature=0,store=False,max_output_tokens=128000)
    return dict(common,messages=[dict(role='user',content=prompt)],max_tokens=128000,thinking={'type':'adaptive'},output_config={'effort':'low'})


def consume(state,event,provider):
    kind=event.get('type')
    if provider=='openai':
        if kind=='response.output_text.delta':state['output']+=event['delta']
        if kind in ('response.completed','response.incomplete','response.failed'):
            response=event['response'];state.update(returned_model=response.get('model'),usage=response.get('usage'),finish_reason=response.get('incomplete_details') or response['status'])
            state['completion']='complete' if kind=='response.completed' else ('output_limit' if (response.get('incomplete_details') or {}).get('reason')=='max_output_tokens' else 'provider_incomplete')
            state['terminal']=True
        if kind=='error':
            state['provider_error']=event.get('error',{})
            raise ValueError('Provider stream error')
    else:
        if kind=='message_start':
            state.update(returned_model=event['message']['model'],usage=event['message'].get('usage',{}))
        if kind=='content_block_delta' and event['delta']['type']=='text_delta':state['output']+=event['delta']['text']
        if kind=='message_delta':
            state['finish_reason']=event['delta'].get('stop_reason');state.setdefault('usage',{}).update(event.get('usage',{}))
        if kind=='message_stop':
            reason=state.get('finish_reason');state['completion']='complete' if reason in ('end_turn','stop_sequence') else ('output_limit' if reason=='max_tokens' else 'provider_incomplete');state['terminal']=True
        if kind=='error':
            state['provider_error']=event.get('error',{})
            raise ValueError('Provider stream error')


def load_keys(path):
    if path.exists():
        if path.stat().st_mode & 0o077:raise ValueError('Credential file must have permissions 600')
        for line in path.read_text().splitlines():
            if '=' not in line or line.lstrip().startswith('#'):continue
            key,value=line.split('=',1);key=key.strip().removeprefix('export ')
            if key in ('OPENAI_API_KEY','ANTHROPIC_API_KEY'):os.environ.setdefault(key,value.strip().strip('\"\''))
    for key in ('OPENAI_API_KEY','ANTHROPIC_API_KEY'):
        if not os.environ.get(key):raise ValueError('Missing '+key+'; configure locally, never paste into chat')


async def run(a):
    load_keys(a.credentials)
    a.output.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.output/'api.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    corpus=json.loads(a.tasks.read_text());tasks=corpus['tasks'];mapping={t['task_id']:t for t in tasks}
    frozen=dict(models=MODELS,task_file_sha256=hashlib.sha256(a.tasks.read_bytes()).hexdigest(),tasks=len(tasks),arms=['raw_schema_requested'],concurrency_per_provider=2,case_seconds=600,deadline=a.deadline)
    manifest=a.output/'api-session.json'
    if manifest.exists() and json.loads(manifest.read_text())!=frozen:raise ValueError('Frozen API session changed')
    atomic_json(manifest,frozen)
    journals={p:Journal(a.output/('api_'+p)/'attempts') for p in MODELS}
    for journal in journals.values():journal.reconcile()
    semaphores={p:asyncio.Semaphore(2) for p in MODELS}
    async with httpx.AsyncClient(timeout=httpx.Timeout(90,connect=30)) as client:
        async def case(provider,task):
            async with semaphores[provider]:
                if time.time()+600>a.deadline:return 'not_admitted'
                body=request(provider,task['prompt'])
                condition=dict(task_id=task['task_id'],model=dict(id=MODELS[provider],revision=MODELS[provider]),provider=provider,prompt=task['prompt'],schema=task['schema'],output_mode='structured',policy='provider_managed',retention=1.,constraint_engine='none',request=body,case_seconds=600)
                journal=journals[provider]
                previous=sorted((r for r in journal.records() if r['condition_id']==condition_id(condition)),key=lambda r:r['finished_at'])
                retry_of=None
                if previous:
                    if a.retry_infrastructure and previous[-1]['completion'] in ('infrastructure_error','transport_error') and len(previous)<3:
                        retry_of=previous[-1]['attempt_id']
                    else:return previous[-1]['completion']
                attempt=journal.start(condition,retry_of=retry_of);state=dict(output='',completion='transport_error',terminal=False)
                atomic_json(attempt.directory/'request.json',body)
                started=time.time();status=None
                try:
                    async with asyncio.timeout(min(600,a.deadline-time.time())):
                        url='https://api.openai.com/v1/responses' if provider=='openai' else 'https://api.anthropic.com/v1/messages'
                        headers={'Authorization':'Bearer '+os.environ['OPENAI_API_KEY' if provider=='openai' else 'ANTHROPIC_API_KEY']}
                        if provider=='anthropic':headers['anthropic-version']='2026-10-21'
                        async with client.stream('POST',url,json=body,headers=headers) as response:
                            status=response.status_code
                            if response.is_error:
                                raw=(await response.aread()).decode(errors='replace')
                                for key in ('OPENAI_API_KEY','ANTHROPIC_API_KEY'):raw=raw.replace(os.environ[key],'[REDACTED]')
                                state['provider_error']=raw[:4000]
                            response.raise_for_status()
                            state['request_id']=response.headers.get('x-request-id') or response.headers.get('request-id')
                            with (attempt.directory/'events.jsonl').open('a',buffering=1) as stream:
                                async for line in response.aiter_lines():
                                    if not line.startswith('data:'):continue
                                    data=line[5:].strip()
                                    if data=='[DONE]':continue
                                    event=json.loads(data);stream.write(json.dumps(event)+'\n');consume(state,event,provider)
                except TimeoutError:state['completion']='time_limit'
                except (httpx.HTTPError,ValueError) as error:
                    state['completion']='infrastructure_error';state['error_type']=type(error).__name__
                state.pop('terminal',None)
                record=attempt.finish([],state.pop('completion'),**state,http_status=status,elapsed_seconds=time.time()-started,peak_hbm_bytes=None)
                atomic_json(a.output/'latest.json',analyze(a.output,mapping,a.bfcl))
                print('API_FINISHED',provider,task['task_id'],record['completion'],flush=True)
                return record['completion']
        # One fixed shortest prompt per benchmark; retained as corpus measurements.
        pilot=[min((t for t in tasks if t['benchmark']==b),key=lambda t:(len(t['prompt']),t['task_id'])) for b in ['JSONSchemaBench','SchemaBench','BFCL']]
        outcomes=await asyncio.gather(*(case(p,t) for p in MODELS for t in pilot))
        providers=list(MODELS)
        gates={p:all(x=='complete' for x in outcomes[i*len(pilot):(i+1)*len(pilot)]) for i,p in enumerate(providers)}
        atomic_json(a.output/'api-pilot.json',dict(passed=all(gates.values()),provider_gates=gates,outcomes=outcomes))
        admitted=[p for p in providers if gates[p]]
        print('API_PROVIDER_GATES',gates,flush=True)
        if not admitted:raise RuntimeError('No provider passed pilot; expansion withheld')
        await asyncio.gather(*(case(p,t) for t in tasks for p in admitted))
        atomic_json(a.output/'api-finished.json',dict(time=time.time(),providers_attempted=admitted,blocked_providers=[p for p in providers if not gates[p]],attempts=sum(len(j.records()) for j in journals.values())))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tasks',type=Path,default=Path('experiments/data/schema-json-followup/tasks.json'))
    ap.add_argument('--credentials',type=Path,default=Path.home()/'.config/kv-cache-research/api.env')
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--bfcl',type=Path,default=Path('/tmp/schema-followup-bfcl'))
    ap.add_argument('--retry-infrastructure',action='store_true')
    ap.add_argument('--deadline',type=float,required=True);asyncio.run(run(ap.parse_args()))
