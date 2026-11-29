"""Full-KV raw attention/logit capture. No parser analysis runs on the GPU host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


def write_json(path, value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def main():
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap=argparse.ArgumentParser()
    ap.add_argument('--cohort',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--deadline',type=float,required=True)
    ap.add_argument('--phase',choices=['pilot','study'],required=True)
    ap.add_argument('--modes',nargs='+',default=['unconstrained','constrained'])
    ap.add_argument('--pilot-seconds',type=int,default=900)
    args=ap.parse_args();started=time.time();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    cohort=json.loads(Path(args.cohort).read_text())
    torch.manual_seed(cohort['seed'])
    print('STAGE load',cohort['model'],flush=True)
    tokenizer=AutoTokenizer.from_pretrained(cohort['model'],revision=cohort['model_revision'])
    model=AutoModelForCausalLM.from_pretrained(cohort['model'],revision=cohort['model_revision'],dtype=torch.bfloat16,attn_implementation='eager').to('cuda').eval()
    eos=model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos)
    manifest={'cohort':cohort,'phase':args.phase,'started_at':started,'deadline':args.deadline,'gpu':torch.cuda.get_device_name(),
              'torch':torch.__version__,'transformers':transformers.__version__,'attention_backend':'eager','attention_storage':'float32 (exact expansion of backend output dtype)',
              'logit_storage':'float32','max_new_tokens':None,'format_policy':'annotation only','timing':'consumed-prefix-predict-next','greedy':True,'eviction':False,'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'layers':model.config.num_hidden_layers,'heads':model.config.num_attention_heads,'vocab_size':model.config.vocab_size}
    write_json(out/'manifest.json',manifest)
    inventory=[]
    def save_array(path,array):
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:np.save(f,array,allow_pickle=False)
        tmp.replace(path)
        h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
        inventory.append({'path':str(path.relative_to(out)),'bytes':path.stat().st_size,'sha256':h.hexdigest()})
    def encode(task):
        text=tokenizer.apply_chat_template([{'role':'user','content':task['prompt']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return text,tokenizer.encode(text,add_special_tokens=False)
    # Verify reproducible unmasked forwards and row normalization before measurements.
    text,ids=encode(cohort['tasks'][0]);x=torch.tensor([ids],device='cuda')
    with torch.inference_mode():
        a=model(input_ids=x,output_attentions=True,use_cache=False,logits_to_keep=1)
        b=model(input_ids=x,output_attentions=True,use_cache=False,logits_to_keep=1)
        logit_error=float((a.logits-b.logits).abs().max())
        attention_error=max(float((u[:,:,-1]-v[:,:,-1]).abs().max()) for u,v in zip(a.attentions,b.attentions))
        row_error=max(float((u[:,:,-1].float().sum(-1)-1).abs().max()) for u in a.attentions)
    checks={'same_prefix_logit_max_abs':logit_error,'same_prefix_attention_max_abs':attention_error,'row_sum_max_error':row_error,'passed':logit_error<=1e-5 and attention_error<=1e-5 and row_error<.02}
    write_json(out/'capture_checks.json',checks)
    del a,b,x;torch.cuda.empty_cache()
    if not checks['passed']:raise RuntimeError('Capture verification failed')
    print('STAGE capture_checks',checks,flush=True)
    xgr=None;compiler=None
    if 'constrained' in args.modes:
        try:
            import xgrammar as xgr
            info=xgr.TokenizerInfo.from_huggingface(tokenizer,vocab_size=model.config.vocab_size)
            compiler=xgr.GrammarCompiler(info,max_threads=2)
        except Exception as exc:
            write_json(out/'constrained_unavailable.json',{'reason':str(exc)})
            print('DROP constrained',str(exc),flush=True)
    schedule=[(mode,i,t) for mode in args.modes for i,t in enumerate(cohort['tasks'])]
    if args.phase=='pilot':
        schedule=[('unconstrained',0,cohort['tasks'][0]),('unconstrained',4,cohort['tasks'][4]),('constrained',0,cohort['tasks'][0])]
    cutoff=min(args.deadline-120,started+args.pilot_seconds) if args.phase=='pilot' else args.deadline-180
    durations=[];records=[]
    for mode,index,task in schedule:
        if time.time()+60>=cutoff:break
        if mode=='constrained' and compiler is None:continue
        if mode=='constrained' and durations and time.time()+max(durations)*1.3+60>cutoff:
            print('DROP constrained insufficient_remaining_time',flush=True);break
        if shutil.disk_usage(out).free<15*1024**3:
            print('STOP storage_reserve',flush=True);break
        ident=f'{index:02d}-{mode}';folder=out/ident;folder.mkdir()
        matcher=None;mask=None
        if mode=='constrained':
            try:
                compiled=compiler.compile_json_schema(json.dumps(task['schema']),strict_mode=False,any_order=False)
                matcher=xgr.GrammarMatcher(compiled);mask=xgr.allocate_token_bitmask(1,model.config.vocab_size)
            except Exception as exc:
                write_json(folder/'skipped.json',{'reason':str(exc)});print('SKIP compile',ident,str(exc),flush=True);continue
        prompt,input_ids=encode(task);prompt_len=len(input_ids)
        meta={'run_id':ident,'task_id':task['task_id'],'mode':mode,'prompt':prompt,'input_ids':input_ids,'prompt_tokens':prompt_len,'eos_ids':sorted(eos),
              'constraint_language':'XGrammar ordered-object schema subset; independent validation required' if matcher else None,
              'output_ids':[],'finish_reason':None,'timing':'consumed-prefix-predict-next'}
        write_json(folder/'run.json',meta)
        print('CASE_START',ident,'prompt',prompt_len,'remaining',int(cutoff-time.time()),flush=True)
        cache=None;token_ids=input_ids;consumed=None;step=0;case_start=time.time()
        with (folder/'steps.jsonl').open('w') as journal,torch.inference_mode():
            while True:
                if time.time()>=cutoff:meta['finish_reason']='deadline';break
                if prompt_len+len(meta['output_ids'])>=model.config.max_position_embeddings:meta['finish_reason']='context_limit';break
                if shutil.disk_usage(out).free<10*1024**3:meta['finish_reason']='storage_limit';break
                before=time.time()
                result=model(input_ids=torch.tensor([token_ids],device='cuda'),past_key_values=cache,use_cache=True,output_attentions=True,logits_to_keep=1)
                cache=result.past_key_values
                attn=torch.stack([w[0,:,-1,:].float() for w in result.attentions])
                logits=result.logits[0,-1].float()
                if not torch.isfinite(attn).all() or not torch.isfinite(logits).all():raise RuntimeError('Nonfinite capture')
                if float((attn.sum(-1)-1).abs().max())>.02:raise RuntimeError('Attention row normalization failed')
                save_array(folder/f'{step:06d}.attention.npy',attn.cpu().numpy())
                save_array(folder/f'{step:06d}.logits.npy',logits.cpu().numpy())
                chosen_logits=logits.clone()
                if matcher:
                    matcher.fill_next_token_bitmask(mask)
                    xgr.apply_token_bitmask_inplace(chosen_logits.unsqueeze(0),mask.to('cuda'))
                    save_array(folder/f'{step:06d}.mask.npy',mask.numpy())
                    if not torch.isfinite(chosen_logits).any():meta['finish_reason']='empty_mask';break
                token=int(chosen_logits.argmax().item())
                row={'step':step,'consumed_token_id':consumed,'position':prompt_len-1+step,'next_token_id':token,'seconds':time.time()-before,'key_count':attn.shape[-1]}
                journal.write(json.dumps(row)+'\n');journal.flush()
                del result,attn,logits,chosen_logits
                if token in eos:
                    meta['finish_reason']='eos';break
                if matcher and not matcher.accept_token(token):raise RuntimeError('Matcher rejected selected token')
                meta['output_ids'].append(token);token_ids=[token];consumed=token;step+=1
                if step%32==0:
                    write_json(folder/'run.json',meta)
                    print('PROGRESS',ident,'tokens',step,'seconds',round(time.time()-case_start,1),'remaining',int(cutoff-time.time()),flush=True)
        meta.update(output=tokenizer.decode(meta['output_ids'],skip_special_tokens=False),elapsed_seconds=time.time()-case_start,captured_steps=step+1)
        write_json(folder/'run.json',meta);records.append(meta);durations.append(meta['elapsed_seconds'])
        write_json(out/'inventory.json',inventory)
        print('CASE_DONE',ident,meta['finish_reason'],len(meta['output_ids']),round(meta['elapsed_seconds'],1),flush=True)
        del cache;torch.cuda.empty_cache()
        if meta['finish_reason'] in ('deadline','storage_limit'):break
    write_json(out/'inventory.json',inventory)
    write_json(out/'done.json',{'records':[{'run_id':r['run_id'],'finish_reason':r['finish_reason'],'seconds':r['elapsed_seconds'],'tokens':len(r['output_ids'])} for r in records],
                                'elapsed_seconds':time.time()-started,'finished_at':time.time()})
    print('STAGE done',len(records),flush=True)


if __name__=='__main__':main()
