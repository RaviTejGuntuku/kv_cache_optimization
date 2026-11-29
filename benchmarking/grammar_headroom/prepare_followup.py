"""Prepare balanced, resumable batches and pinned model-specific prompt tokens."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from huggingface_hub import model_info
from transformers import AutoTokenizer
import xgrammar as xg
from benchmarking.grammar_headroom.constraints import support_issues
from benchmarking.grammar_headroom.journal import atomic_json

MODELS={
 'Qwen/Qwen3-8B':'b968826d9c46dd6066d109eabc6255188de91218',
 'Qwen/Qwen3-14B':'40c069824f4251a91eefaf281ebe4c544efd3e18',
 'mistralai/Mistral-7B-Instruct-v0.3':None,
 'mistralai/Mistral-Small-24B-Instruct-2501':None,
}


def batches(tasks):
    groups=defaultdict(list)
    for task in tasks:
        key=task['stratum'] if task['benchmark']=='BFCL' else task['benchmark']
        groups[key].append(task)
    # Alternate short/long source prompt ranks to avoid an all-short first batch.
    for key,rows in groups.items():
        rows.sort(key=lambda t:(len(t['prompt']),t['task_id']))
        ordered=[]
        while rows:
            ordered.append(rows.pop(0))
            if rows:ordered.append(rows.pop())
        groups[key]=ordered
    for index in range(10):
        batch=[]
        for key,rows in groups.items():
            count=10 if key in ('SchemaBench','JSONSchemaBench') else 5
            batch+=rows[index*count:(index+1)*count]
        if len(batch)!=40:raise ValueError('Unbalanced batch')
        yield batch


def prepare(tasks,model_id,output):
    revision=MODELS[model_id] or model_info(model_id).sha
    tok=AutoTokenizer.from_pretrained(model_id,revision=revision)
    config=__import__('transformers').AutoConfig.from_pretrained(model_id,revision=revision)
    eos=tok.eos_token_id
    compiler=xg.GrammarCompiler(xg.TokenizerInfo.from_huggingface(tok,vocab_size=config.vocab_size,stop_token_ids=[eos]))
    output.mkdir(parents=True,exist_ok=True)
    support={};prepared=[]
    for batch_index,batch in enumerate(batches(tasks)):
        for task in batch:
            issues=support_issues(task['schema'])
            if not issues:
                try:compiler.compile_json_schema(task['schema'],strict_mode=False)
                except Exception as error:issues=[f'compile_error: {error}']
            support[task['task_id']]=issues
            prompts={'structured':task['prompt']}
            if task['benchmark']=='BFCL':
                prompts['relaxed']='Select the correct function calls and argument values. Output ordinary Python-style calls with literal keyword arguments, one call per line, without explanation or Markdown.\nRequest:\n'+json.dumps(task['original']['question'])+'\nAvailable functions:\n'+json.dumps(task['original']['function'])
            for mode,prompt in prompts.items():
                template={'tokenize':True,'add_generation_prompt':True}
                if model_id.startswith('Qwen/'):template['enable_thinking']=False
                ids=tok.apply_chat_template([{'role':'user','content':prompt}],**template)
                prepared.append(dict(task_id=task['task_id'],batch=batch_index,output_mode=mode,
                    input_ids=ids,prompt=prompt,schema=task['schema'],schema_support_verified=not issues))
    atomic_json(output/'prepared.json',dict(model={'id':model_id,'revision':revision},tasks=prepared,support_issues=support,
        xgrammar_version=__import__('importlib.metadata',fromlist=['version']).version('xgrammar'),
        task_manifest_sha256=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()))
    print('PREPARED',model_id,len(prepared),'supported',sum(not v for v in support.values()),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tasks',type=Path,required=True)
    ap.add_argument('--model',choices=MODELS,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();prepare(json.loads(a.tasks.read_text())['tasks'],a.model,a.output)
