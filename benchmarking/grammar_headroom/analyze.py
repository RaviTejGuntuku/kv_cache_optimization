"""Verify synced raw cases, score locally, and export prefix traces for the webpage."""
import argparse
import gzip
import hashlib
import json
import signal
from contextlib import ExitStack
from pathlib import Path
from jsonschema.validators import validator_for
from transformers import AutoTokenizer
from benchmarking.grammar_headroom.parser import RULES,annotate
from benchmarking.grammar_headroom.diagnostics import diagnose,attach_emission_steps,REVISION


def classification(outcome):
    """Hierarchy for the schema-defined language; preserve historical leaf outcomes."""
    if outcome in ('syntactic_failure','wrong_result'):
        return {'error_category':'grammar_violation',
                'error_subtype':'json_syntax' if outcome=='syntactic_failure' else 'schema_constraint',
                'grammar_compliance':False}
    return {'error_category':None if outcome=='pass' else outcome,
            'error_subtype':None,'grammar_compliance':True if outcome=='pass' else None}


def _score(text,finish,schema):
    if finish in ('deadline','position_limit','infrastructure_failure'):
        return 'infrastructure_failure',{},'Wall-clock, positional, or infrastructure interruption; unscorable'
    if finish=='length':
        return 'generation_cut_off',{'json_validity':False,'schema_compliance':False},'Reached max_new_tokens; independent validity recorded below'
    raw=text.strip()
    if raw.startswith('```') or (raw and raw[0] not in '{["-0123456789tfn'):
        return 'output_contract_failure',{'json_validity':False,'schema_compliance':False},'Output begins with material outside the JSON artifact contract'
    def invalid_constant(x):raise ValueError('Non-JSON constant '+x)
    try:value=json.loads(text,parse_constant=invalid_constant)
    except (ValueError,RecursionError) as e:return 'syntactic_failure',{'json_validity':False,'schema_compliance':False},str(e)
    try:
        error=next(validator_for(schema)(schema).iter_errors(value),None)
    except Exception as e:return 'infrastructure_failure',{'json_validity':True},'Validator error: '+str(e)
    if error:return 'wrong_result',{'json_validity':True,'schema_compliance':False},f'{error.json_path}: {error.message}'
    return 'pass',{'json_validity':True,'schema_compliance':True},'Complete output parses and satisfies the schema (format annotations not enforced).'


def score(text,finish,schema):
    def expired(*args):raise TimeoutError('Validator exceeded five seconds')
    old=signal.signal(signal.SIGALRM,expired);signal.alarm(5)
    try:return _score(text,finish,schema)
    finally:signal.alarm(0);signal.signal(signal.SIGALRM,old)


def _finish_trace(raw,r,ids,details,task,prefixes,manifest):
    steps=raw.get('steps',[])
    if steps:
        removed=lambda values:sum(len(e.get('positions',[])) for s in values for e in s['evictions'])
        r['scores']['prefill_removed_entries']=removed(steps[:1])
        r['scores']['decode_removed_entries']=removed(steps[1:])
        r['scores']['actual_final_evicted_fraction']=1-steps[-1]['retained_kv_bytes']/(manifest['kv_bytes_per_token']*(task['prompt_tokens']+len(ids)))
    if details is not None:
        attach_emission_steps(details,raw.get('output',''),prefixes)
        r['source_diagnostics']=details
        if task.get('verification_schema') and r['scores'].get('json_validity'):
            _,extra,_=score(raw.get('output',''),raw['finish_reason'],task['verification_schema'])
            r['scores']['native_verification_compliance']=extra.get('schema_compliance')


def export(run_dir,dest,*,publish=True):
    manifest=json.loads((run_dir/'manifest.json').read_text());cohort=manifest['cohort']
    tokenizer=AutoTokenizer.from_pretrained(cohort['model'],revision=cohort['model_revision'])
    dest.mkdir(parents=True,exist_ok=True)
    summary=[];counts={};reused=0;settings_hash=hashlib.sha256(json.dumps(manifest['settings'],sort_keys=True).encode()).hexdigest()
    for index,task in enumerate(cohort['tasks']):
        task_output={'benchmark':task.get('source','JSONSchemaBench')+' / '+task['band'],'task_id':task['task_id'],'language':'JSON','input':task['input'],
                     'capacity_mode':'prompt_plus_budget' if 'decode_budgets' in cohort else 'legacy','decode_budgets':cohort.get('decode_budgets'),'model':cohort['model'],'adaptation':task.get('adaptation'),'schema':task['schema'],'prompt_tokens':task['prompt_tokens'],'source_split':task['source_split'],
                     'input_token_pieces':tokenizer.convert_ids_to_tokens(task['input_ids']) if 'input_ids' in task else [],
                     'grammar':{'source':'RFC 8259 JSON syntax; prefix-only recursive parser','productions':[{'id':k,'rule':v} for k,v in RULES.items()]},'runs':[]}
        for path in sorted(run_dir.glob(f'{index:02d}-*.json.gz')):
            checksum=path.with_suffix(path.suffix+'.sha256')
            if not checksum.exists():continue
            data=path.read_bytes()
            if hashlib.sha256(data).hexdigest()!=checksum.read_text().strip():raise ValueError('Checksum mismatch '+str(path))
            raw=json.loads(gzip.decompress(data));source=raw.get('reused_from')
            if source:
                baseline=run_dir/(source+'.json.gz');baseline_data=baseline.read_bytes()
                if hashlib.sha256(baseline_data).hexdigest()!=baseline.with_suffix('.gz.sha256').read_text().strip():raise ValueError('Reused baseline checksum mismatch')
                ref=json.loads(gzip.decompress(baseline_data))
                assert raw['capacity']>=task['prompt_tokens']+len(ref['output_ids'])
                raw={**ref,**raw,'elapsed_seconds':None,'peak_hbm_bytes':None}
                reused+=1
            trace=dest/((cohort['model'].split('/')[-1]+'-' if 'decode_budgets' in cohort else '')+raw['run_id']+('.trace.json.gz' if 'decode_budgets' in cohort else '.trace.json'))
            fingerprint=hashlib.sha256(data).hexdigest()
            summary_path=trace.with_name(trace.name+'.summary.json')
            if summary_path.exists():cached=json.loads(summary_path.read_text())
            else:cached=json.loads(gzip.decompress(trace.read_bytes()) if trace.suffix=='.gz' else trace.read_bytes()) if trace.exists() else None
            if cached and cached.get('raw_sha256')==fingerprint and ('decode_budgets' not in cohort or cached.get('export_revision')==REVISION):
                r=cached['run']
            else:
                details=None
                if 'decode_budgets' in cohort:
                    details=diagnose(raw.get('output',''),raw['finish_reason'],task['schema'])
                    outcome,scores,diagnostic=details['outcome'],details['scores'],details['message']
                else:outcome,scores,diagnostic=score(raw.get('output',''),raw['finish_reason'],task['schema'])
                # Cutoff is primary, but independent final-document validity remains measurable.
                if outcome=='generation_cut_off':
                    _,scores,detail=score(raw.get('output',''),'eos',task['schema']);diagnostic+='; '+detail
                r={**{k:raw.get(k) for k in ['run_id','policy','capacity','output','elapsed_seconds','peak_hbm_bytes','finish_reason']},
                   'outcome':outcome,'scores':scores,'diagnostic':raw.get('error',diagnostic),'steps':[],
                   'parameters':{'model':cohort['model'],'model_revision':cohort['model_revision'],'evaluation_revision':'jsonschema-4.25.1-format-off-v1','decoding_mode':'unconstrained',
                                 'seed':raw['seed'],'prompt_sha256':task['prompt_sha256'],'decoding_settings_sha256':settings_hash}}
                if source:
                    r['reused_from']=source;r['diagnostic']='REUSED UNPRESSURED FULL-KV CONTROL: '+r['diagnostic']
                    r['trace_note']='Prefix and payload trace from full KV; no independent policy timing or metadata measurement.'
                ids=[];prefixes=[]
                tmp=trace.with_suffix('.tmp')
                with ExitStack() as stack:
                    stream=stack.enter_context(gzip.open(tmp,'wt',compresslevel=3,encoding='utf-8') if trace.suffix=='.gz' else tmp.open('w'))
                    stream.write('{"raw_sha256":'+json.dumps(fingerprint)+',"export_revision":'+json.dumps(REVISION)+',"run":{"steps":[')
                    for step_index,step in enumerate(raw.get('steps',[])):
                        if step['token_id'] is not None:ids.append(step['token_id'])
                        prefix=tokenizer.decode(ids,skip_special_tokens=False)
                        prefixes.append((step['step'],prefix))
                        annotated={**step,'metadata_bytes':None if source else step.get('metadata_bytes'),'kv_byte_cap':raw['capacity']*manifest['kv_bytes_per_token'] if raw['capacity'] else None,'prefix':prefix,'token':tokenizer.decode([step['token_id']]) if step['token_id'] is not None else '',**annotate(prefix)}
                        if step_index:stream.write(',')
                        stream.write(json.dumps(annotated,separators=(',',':')))
                    stream.write(']')
                    # Metadata is completed below; close the JSON object after it.
                    _finish_trace(raw,r,ids,details,task,prefixes,manifest)
                    for key,value in r.items():
                        if key!='steps':
                            stream.write(','+json.dumps(key)+':')
                            json.dump(value,stream,separators=(',',':'))
                    stream.write('}}')
                tmp.replace(trace)
                if 'decode_budgets' in cohort:
                    summary_tmp=summary_path.with_suffix('.tmp');summary_tmp.write_text(json.dumps({'raw_sha256':fingerprint,'export_revision':REVISION,'run':{k:v for k,v in r.items() if k!='steps'}}));summary_tmp.replace(summary_path)
                del prefixes
            r.update(classification(r['outcome']))
            if not source:counts[r['outcome']]=counts.get(r['outcome'],0)+1
            # Matrix aliases share a measurement id; full KV was run once, not once per alias.
            aliases=[(c,1.) for c in cohort.get('context_limits',[])] if raw['policy']=='full_kv' else [(c,p) for c in cohort.get('context_limits',[]) for p in cohort.get('preservation_fractions',[]) if int(c*p)==raw['capacity']]
            if 'decode_budgets' in cohort:aliases=[(raw['capacity'],None)]
            for c,p in aliases:
                record={**r,'measurement_id':raw['run_id'],'run_id':raw['run_id']+f'-ctx{c}',
                        'parameters':{**r['parameters'],'context_limit':c,'preservation_fraction':p},'trace_url':trace.name}
                if 'decode_budgets' in cohort:
                    record['parameters'].update(capacity_mode='prompt_plus_budget',decode_budget=None if raw['capacity'] is None else raw['capacity']-task['prompt_tokens'])
                    record['measurement_id']=cohort['model'].split('/')[-1]+'-'+raw['run_id']
                    record['run_id']=record['measurement_id']
                record.pop('steps',None)
                task_output['runs'].append(record)
        summary.append(task_output)
    payload={'tasks':summary,'study':{'is_fixture':bool(manifest.get('settings',{}).get('fixture')),'manifest':manifest,'completed_unique_cases':sum(counts.values()),'completed_records':sum(counts.values())+reused,'reused_unpressured_cases':reused,'outcome_counts':counts,
        'grammar_violation_count':counts.get('syntactic_failure',0)+counts.get('wrong_result',0),
        'grammar_definition':'JSON syntax plus the task JSON Schema; format annotations are not enforced. Grammar violation subtypes are JSON syntax and schema constraint. This is language compliance, not a claim of exact CFG compilation.',
        'gpu_smoke':json.loads((run_dir/'smoke.json').read_text()) if (run_dir/'smoke.json').exists() else None}}
    if publish:
        tmp=dest/'latest.tmp';tmp.write_text(json.dumps(payload,separators=(',',':')));tmp.replace(dest/'latest.json')
    print(json.dumps({'verified_unique_cases':sum(counts.values()),'outcomes':counts,'output':str(dest/'latest.json')}),flush=True)
    return payload

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run-dir',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--schema-grammar',action='store_true');args=ap.parse_args();export(args.run_dir,args.output)
    if args.schema_grammar:
        from benchmarking.grammar_headroom.schema_grammar import export as export_grammar
        export_grammar(args.output/'latest.json')
