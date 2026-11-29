"""Raw-only bounded GPU study. Run as python -m benchmarking.grammar_headroom.run."""
import argparse
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from benchmarking.grammar_headroom.engine import EvictionEngine


def save(path, value):
    data=gzip.compress(json.dumps(value,separators=(',',':')).encode())
    temp=path.with_suffix('.tmp');temp.write_bytes(data);temp.replace(path)
    path.with_suffix(path.suffix+'.sha256').write_text(hashlib.sha256(data).hexdigest()+'\n')


def build_schedule(cohort):
    schedule=[]
    budgets=cohort.get('decode_budgets',cohort.get('capacities',[]))
    for round_index,budget in enumerate(budgets):
        for task_index,task in enumerate(cohort['tasks']):
            capacity=task['prompt_tokens']+budget if 'decode_budgets' in cohort else budget
            policies=cohort.get('policies',['random','h2o'])
            if task_index%2:policies=list(reversed(policies))
            cells=([('full_kv',None)] if round_index==0 else [])+[(p,capacity) for p in policies]
            schedule.extend((task_index,task,p,c) for p,c in cells)
    return schedule


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cohort',required=True);ap.add_argument('--output',required=True);ap.add_argument('--deadline',type=float,required=True);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    started=time.time();out=Path(args.output);out.mkdir(parents=True,exist_ok=args.resume)
    cohort=json.loads(Path(args.cohort).read_text())
    print('STAGE model_load',cohort['model'],flush=True)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    model=AutoModelForCausalLM.from_pretrained(cohort['model'],revision=cohort['model_revision'],torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    tokenizer=AutoTokenizer.from_pretrained(cohort['model'],revision=cohort['model_revision'])
    eos=model.generation_config.eos_token_id
    eos=[eos] if isinstance(eos,int) else list(eos)
    settings={'greedy':True,'max_new_tokens':cohort['max_new_tokens'],'mask':False,'recent_fraction':.5,'seed':cohort['seed']}
    manifest={'cohort':cohort,'started_at':started,'deadline':args.deadline,'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
              'kv_bytes_per_token':2*model.config.num_hidden_layers*model.config.num_key_value_heads*model.config.head_dim*2,
              'transformers':'4.57.1','settings':settings,'implementation':'GQA H2O: sum accumulated attention across query heads sharing a KV head; half recent reserve, shared with random; full prefill then bounded decode; original RoPE positions.',
              'timing_note':'Research instrumentation is included; not an optimized serving-throughput benchmark.', 'prefill_note':'First output token logits are computed with full prefill; step-0 removals affect subsequent predictions.'}
    if (out/'manifest.json').exists():
        prior=json.loads((out/'manifest.json').read_text())
        assert prior['cohort']==cohort and prior['settings']==settings, 'Resume configuration mismatch'
        (out/f'resume-{int(started)}.json').write_text(json.dumps({'resumed_at':started,'reason':'skip provably unpressured controls; completed measurements preserved'}))
    else:
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('STAGE smoke_zero_eviction',flush=True)
    ids=torch.tensor([cohort['tasks'][0]['input_ids'][:64]],device='cuda')
    with torch.inference_mode():
        native=model.generate(ids,max_new_tokens=8,do_sample=False,pad_token_id=tokenizer.eos_token_id)[0,ids.shape[1]:].tolist()
    while native and native[-1] in eos:native.pop()
    checks=[]
    for policy in ['full_kv',*cohort.get('policies',['random','h2o'])]:
        engine=EvictionEngine(model,policy,128,cohort['seed']);tokens,steps,finish=engine.generate(ids,8,args.deadline,eos)
        checks.append({'policy':policy,'matches_native':tokens==native,'no_evictions':all(not s['evictions'] for s in steps)})
        del engine
    if not all(c['matches_native'] and c['no_evictions'] for c in checks):
        (out/'smoke.json').write_text(json.dumps({'passed':False,'checks':checks}));raise RuntimeError('GPU zero-eviction equivalence failed')
    # Actual physical deletion on GPU is a separate smoke gate.
    for policy in cohort.get('policies',['random','h2o']):
        engine=EvictionEngine(model,policy,32,cohort['seed']);tokens,steps,finish=engine.generate(ids,4,args.deadline,eos)
        expected=2*model.config.num_hidden_layers*model.config.num_key_value_heads*model.config.head_dim*2*32
        assert steps[0]['evictions'] and all(s['retained_kv_bytes']==expected for s in steps)
        del engine
    (out/'smoke.json').write_text(json.dumps({'passed':True,'checks':checks,'physical_eviction':True},indent=2))
    print('STAGE measurement smoke=PASS',flush=True)
    completed=0;durations=[]
    schedule=build_schedule(cohort)
    for task_index,task,policy,capacity in schedule:
        if time.time()+30>=args.deadline:break
        ident=f'{task_index:02d}-{policy}-{capacity or 0}'
        existing=out/(ident+'.json.gz')
        checksum=existing.with_suffix(existing.suffix+'.sha256')
        if existing.exists() and checksum.exists():
            assert hashlib.sha256(existing.read_bytes()).hexdigest()==checksum.read_text().strip()
            prior_case=json.loads(gzip.decompress(existing.read_bytes()))
            if prior_case.get('elapsed_seconds') is not None:durations.append(prior_case['elapsed_seconds'])
            print('CASE_ALREADY_COMPLETE',ident,flush=True);continue
        baseline=out/f'{task_index:02d}-full_kv-0.json.gz'
        if capacity and baseline.exists():
            reference=json.loads(gzip.decompress(baseline.read_bytes()))
            if reference['finish_reason']=='eos' and capacity>=task['prompt_tokens']+len(reference['output_ids']):
                save(existing,{'task_index':task_index,'task_id':task['task_id'],'run_id':ident,'policy':policy,'capacity':capacity,
                               'seed':cohort['seed'],'reused_from':reference['run_id'],'reason':'Full-KV trajectory fits cap; zero eviction throughout. No separate timing or metadata claim.'})
                print('CASE_REUSE_UNPRESSURED',ident,flush=True);continue
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        case_start=time.time()
        print(f'CASE {completed+1} task={task_index+1}/{len(cohort["tasks"])} id={task["task_id"]} band={task["band"]} prompt={task["prompt_tokens"]} policy={policy} cap={capacity} remaining={args.deadline-time.time():.0f}s',flush=True)
        raw={'task_index':task_index,'task_id':task['task_id'],'run_id':ident,'policy':policy,'capacity':capacity,'seed':cohort['seed']}
        try:
            engine=EvictionEngine(model,policy,capacity,cohort['seed'])
            tokens,steps,finish=engine.generate(torch.tensor([task['input_ids']],device='cuda'),cohort['max_new_tokens'],min(args.deadline,time.time()+cohort.get('case_seconds_by_band',{}).get(task['band'],cohort.get('case_seconds',300))),eos)
            torch.cuda.synchronize()
            for step in steps:
                step['first_affected_forward_output_token']=step['step']+1
                step['first_affected_prediction_output_token']=step['step']+2
            raw.update(output_ids=tokens,steps=steps,finish_reason=finish,output=tokenizer.decode(tokens,skip_special_tokens=False),
                       elapsed_seconds=time.time()-case_start,peak_hbm_bytes=torch.cuda.max_memory_allocated())
            if capacity:
                expected=2*model.config.num_hidden_layers*model.config.num_key_value_heads*model.config.head_dim*2*capacity
                assert all(s['retained_kv_bytes']<=expected for s in steps)
            del engine
        except Exception as e:
            raw.update(finish_reason='infrastructure_failure',error=f'{type(e).__name__}: {e}',elapsed_seconds=time.time()-case_start)
            save(out/(ident+'.json.gz'),raw)
            print('STAGE abort_infrastructure',raw['error'],flush=True)
            raise
        save(out/(ident+'.json.gz'),raw);completed+=1;durations.append(time.time()-case_start)
        print(f'CASE_DONE {ident} output_tokens={len(raw["output_ids"])} finish={raw["finish_reason"]} seconds={raw["elapsed_seconds"]:.2f}',flush=True)
        del raw,steps,tokens;gc.collect()
    (out/'done.json').write_text(json.dumps({'new_measured_cases':completed,'completed_records':len(list(out.glob('*.json.gz.sha256'))),'elapsed_seconds':time.time()-started,'finished_at':time.time()}))
    print('STAGE done cases=',completed,flush=True)

if __name__=='__main__':main()
