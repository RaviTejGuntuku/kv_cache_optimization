"""Frozen development suite: token-mask replay, NOT model generation or accuracy.

Original schemas and valid/invalid probes remain unchanged. A rejected valid wire
is evidence about that serialization, not proof that the value is unrepresentable.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import tempfile
import time

from implementation.tests.check_contract_tasks import MANIFEST, verify
from implementation.run_semantic_tasks import COMPILER,RUNTIME
from implementation.probe_generation import probe
from implementation.task_manifest import load_manifest


def schema_order(value,schema):
    if not isinstance(schema,dict):return value
    if isinstance(value,dict):
        props=schema.get('properties',{})
        keys=[k for k in props if k in value]+[k for k in value if k not in props]
        return {k:schema_order(value[k],props.get(k,{})) for k in keys}
    if isinstance(value,list):
        items=schema.get('items',{})
        return [schema_order(v,items) for v in value]
    return value


def run(tokenizer_path, output, task_ids=None, manifest_path=MANIFEST):
    import llguidance
    import llguidance.hf
    import xgrammar as xg
    from transformers import AutoTokenizer
    manifest=load_manifest(manifest_path)
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    vocab_size=len(tokenizer); eos=tokenizer.eos_token_id
    ll_tokenizer=llguidance.hf.from_tokenizer(tokenizer,n_vocab=vocab_size,eos_token=eos)
    info=xg.TokenizerInfo.from_huggingface(tokenizer,vocab_size=vocab_size,stop_token_ids=[eos])
    compiler=xg.GrammarCompiler(info,max_threads=1,cache_enabled=False)
    report=dict(mode='cpu_token_mask_replay',model_inference=False,original_schemas=all(t.get('schema_origin','original')=='original' for t in manifest['tasks']),
                manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),manifest=str(manifest_path),
                compiler_sha256=hashlib.sha256(COMPILER.read_bytes()).hexdigest(),
                runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),
                versions={p:importlib.metadata.version(p) for p in ['xgrammar','llguidance','transformers','jsonschema']},
                settings=dict(xgrammar=dict(strict_mode=False,any_order=False),xgrammar_any_order=dict(strict_mode=False,any_order=True),
                              llguidance=dict(lenient=False,coerce_one_of=False)),tasks=[])
    output.parent.mkdir(parents=True,exist_ok=True)
    for task in manifest['tasks']:
        if task_ids and task['id'] not in task_ids: continue
        row=dict(id=task['id'],schema_origin=task.get('schema_origin','original'),schema_sha256=task['schema_sha256'],target_outcome=task['target_outcome'],systems={})
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'schema.json';path.write_text(json.dumps(task['schema']))
            started=time.perf_counter()
            p=subprocess.run([str(COMPILER),str(path),'8192'],capture_output=True,text=True,timeout=60)
            result=json.loads(p.stdout)
            row['systems']['ours']=dict(status=result['status'],code=result.get('code'),
                compile_seconds=time.perf_counter()-started,scope='compiler only; generation tested separately')
        if result['status']=='compiled':
            case=dict(id=task['id'],schema=task['schema'],task=task['input']['prompt_or_description'],source='',max_output_bytes=8192)
            own=[]
            for candidate in task.get('probes',[]):
                own.append(dict(label=candidate['label'],oracle_valid=candidate['expected_valid'],**probe(case,candidate['instance'])))
            row['systems']['ours'].update(scope='scripted value reachability; not model accuracy',probes=own,
                invalid_probes_accepted=sum(p['accepted_value'] and not p['oracle_valid'] for p in own),
                valid_probes_blocked=sum(not p['accepted_value'] and p['oracle_valid'] for p in own))
        for engine in ['xgrammar','xgrammar_any_order','llguidance']:
            print('START',task['id'],engine,flush=True)
            entry=dict(probes=[]); started=time.perf_counter()
            try:
                if engine.startswith('xgrammar'):
                    compiled=compiler.compile_json_schema(task['schema'],strict_mode=False,any_order=(engine=='xgrammar_any_order'))
                else:
                    grammar=llguidance.LLMatcher.grammar_from_json_schema(json.dumps(task['schema']),
                                  defaults=json.dumps(dict(lenient=False,coerce_one_of=False)))
                    initial_matcher=llguidance.LLMatcher(ll_tokenizer,grammar)
                    entry['warnings']=initial_matcher.get_grammar_warnings()
                    if initial_matcher.is_error(): raise RuntimeError(initial_matcher.get_error())
                entry.update(status='compiled',compile_seconds=time.perf_counter()-started)
                for candidate in task.get('probes',[]):
                    value=schema_order(candidate['instance'],task['schema']) if engine=='xgrammar' else candidate['instance']
                    wire=json.dumps(value,ensure_ascii=False,separators=(',',':'))
                    ids=tokenizer.encode(wire,add_special_tokens=False)+[eos]
                    matcher=xg.GrammarMatcher(compiled) if engine.startswith('xgrammar') else llguidance.LLMatcher(ll_tokenizer,grammar)
                    mask=xg.allocate_token_bitmask(1,vocab_size) if engine.startswith('xgrammar') else None
                    accepted=True
                    for token in ids:
                        if engine.startswith('xgrammar'):
                            matcher.fill_next_token_bitmask(mask)
                            allowed=(int(mask[0,token//32].item())>>(token%32))&1
                            if not allowed: accepted=False;break
                            if not matcher.accept_token(token): raise AssertionError('mask/matcher disagreement')
                        else:
                            bias=matcher.compute_logit_bias()
                            if matcher.is_error(): raise RuntimeError(matcher.get_error())
                            if bias[token]!=200: accepted=False;break
                            matcher.consume_token(token)
                            if matcher.is_error(): raise AssertionError(matcher.get_error())
                    entry['probes'].append(dict(label=candidate['label'],oracle_valid=candidate['expected_valid'],
                        wire=wire,accepted_including_eos=accepted,tokens=len(ids)))
                entry['invalid_probes_accepted']=sum(p['accepted_including_eos'] and not p['oracle_valid'] for p in entry['probes'])
                entry['valid_probes_blocked']=sum(not p['accepted_including_eos'] and p['oracle_valid'] for p in entry['probes'])
            except Exception as exc:
                entry.update(status='error',error=str(exc))
            entry['total_seconds']=time.perf_counter()-started
            row['systems'][engine]=entry
            print('DONE',task['id'],engine,entry['status'],flush=True)
        report['tasks'].append(row)
        output.write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--tasks',nargs='+')
    parser.add_argument('--manifest',type=Path,default=MANIFEST)
    args=parser.parse_args();run(args.tokenizer,args.output,args.tasks,args.manifest)
