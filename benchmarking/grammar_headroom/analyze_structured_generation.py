"""Verify the new cohort and derive conformance/performance results on the Mac."""
import argparse
import collections
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import statistics
from urllib.parse import urlencode

from benchmarking.setup.finalize_headroom_results import _inventory
from .structured_generation_protocol import parse_document, score
from .structured_generation_manual import score_manual


def container_depth(value):
    if isinstance(value,dict):
        return 1+max((container_depth(v) for v in value.values()),default=0)
    if isinstance(value,list):
        return 1+max((container_depth(v) for v in value),default=0)
    return 0


def performance(row):
    t,w=row['timings'],row['work']
    ratio=lambda n,d:n/d if d>0 else None
    return dict(reasoning_model_tokens_per_second=ratio(w['reasoning_generated'],t['T_reason']),
        final_model_tokens_per_second=ratio(w['final_generated'],t['T_final']),
        compile_inclusive_final_tokens_per_second=ratio(w['final_generated'],t['T_setup']+t['T_final']),
        request_model_tokens_per_second=ratio(w['reasoning_generated']+w['final_generated'],t['T_request']))


def distribution(values):
    values=sorted(v for v in values if v is not None)
    return dict(n=len(values),median=statistics.median(values) if values else None,
                p90=values[max(0,math.ceil(.9*len(values))-1)] if values else None)


def cache_timing_pairs(records, model, system):
    own=[r for r in records if r['model']==model and r['system']==system
         and r['status']!='unsupported_schema']
    cold={(r['task_id'],r['seed']):r for r in own if r['phase'] in ['pilot','primary']}
    return [(cold[(r['task_id'],r['seed'])],r) for r in own if r['phase']=='warm'
            and (r['task_id'],r['seed']) in cold]


def diagnostic_key(error):
    value = dict(error)
    if 'context' in value:
        value['context'] = sorted(diagnostic_key(e) for e in value['context'])
    return json.dumps(value, sort_keys=True)


def validate(root):
    manifest = json.loads((root/'run_manifest.json').read_text())
    records = [json.loads(p.read_text()) for p in sorted((root/'raw').glob('*/final.json'))]
    planned = {r['attempt_id']:r for r in manifest['planned_cells']}
    checks = dict(finished='finished_at' in manifest,
                  complete_grid=len(records)==len(planned),
                  unique=len({r['attempt_id'] for r in records})==len(records),
                  correct_grid={r['attempt_id'] for r in records}==set(planned),
                  no_runtime_failures=all(r['status']!='runtime_failure' for r in records),
                  scores_recompute=True, correct_conditions=True, budgets=True,
                  reasoning_before_final=True)
    for row in records:
        expected = planned.get(row['attempt_id'], {})
        checks['correct_conditions'] &= all(row.get(k)==expected.get(k) for k in ['task_id','model','revision','seed','phase','system'])
        budgets = manifest['budgets']
        checks['budgets'] &= row['work']['reasoning_generated']<=budgets['reasoning'] and row['work']['final_generated']<=budgets['final']
        if any(c['phase']=='final' for c in row['calls']):
            checks['reasoning_before_final'] &= row['reasoning'].get('mode') in ['native','prompted_scratchpad']
        if row['status'] in ['valid','json_error','schema_error']:
            scorer = score_manual if manifest.get('normalization_version','').startswith('handwritten-') else score
            observed = scorer(row['output'], row['schema'])
            for key, value in observed.items():
                if key=='errors':
                    same = collections.Counter(diagnostic_key(e) for e in value)==collections.Counter(diagnostic_key(e) for e in row['errors'])
                else:
                    same = row.get(key)==value
                checks['scores_recompute'] &= same
    return dict(passed=all(checks.values()), checks=checks, planned=len(planned),
                records=len(records), statuses=dict(collections.Counter(r['status'] for r in records)))


def verify(root):
    if _inventory(root) != json.loads((root/'artifact_inventory.json').read_text())['files']:
        raise ValueError('Raw artifacts do not match remote inventory')
    result = validate(root)
    if not result['passed']:
        raise ValueError('Measurement invariants failed: '+json.dumps(result))
    return result


def analyze(root):
    report = verify(root)
    manifest = json.loads((root/'run_manifest.json').read_text())
    raw = [json.loads(p.read_text()) for p in sorted((root/'raw').glob('*/final.json'))]
    dest = root/'analysis'
    dest.mkdir(exist_ok=True)
    write = lambda name, value:(dest/name).write_text(json.dumps(value, indent=2, ensure_ascii=True)+'\n')
    write('validation.json', report)
    write('analysis_manifest.json',dict(
        analyst_host='Mac',analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        validator_version=importlib.metadata.version('jsonschema'),
        raw_inventory_sha256=hashlib.sha256((root/'artifact_inventory.json').read_bytes()).hexdigest()))
    rows = []
    groups = collections.defaultdict(list)
    for r in raw:
        groups[(r['phase'],r['model'],r['system'])].append(r)
        completed = r['status'] in ['valid','json_error','schema_error']
        depth=container_depth(parse_document(r.get('evaluated_output',r['output']))) if r['status'] in ['valid','schema_error'] else None
        rows.append(dict(attempt_id=r['attempt_id'], phase=r['phase'],
             selected_latest=r['phase']=='primary' and manifest.get('purpose')!='integration_smoke',
             benchmark=r['task']['source'], condition=dict(model=dict(id=r['model'],revision=r['revision']),
             task_id=r['task_id'], prompt=r.get('prompt',''), schema=r.get('schema'),
             output_mode=('handwritten LMQL program' if manifest.get('normalization_version','').startswith('handwritten-')
                          else 'LMQL schema-to-regex program') if r['system']=='lmql' else 'whole document',
             constraint_engine=r['system'] if r['system']!='unconstrained' else 'none',
             policy='full_kv', retention=1, context_label='reasoning on; '+('warm compiled schema' if r['phase']=='warm' else 'cold schema')),
             completion='complete' if completed else r['status'], status=r['status'],
             output=r['output'], normalized_output=r.get('evaluated_output',r['output']), json_syntax_ok=r.get('json_syntax_ok'),
             raw_json_syntax_ok=r.get('raw_json_syntax_ok'), interface_wrapping=r.get('interface_wrapping'),
             schema_ok=r.get('schema_ok'), bfcl_task_ok=None, success=r['status']=='valid',
             errors=r.get('errors',[])+([dict(message=r['stop_reason'])] if r.get('stop_reason') else []),
             reasoning=r['reasoning'].get('text',''), reasoning_mode=r['reasoning'].get('mode'),
             decisions=[], calls=[], call_count=len(r['calls']),
             trace_available=False, score_note=manifest.get('score_profile','Strict JSON parsing; Markdown is not removed; original-schema validation.'),
             timings=r['timings'], work=r['work'], seed=r['seed'], seconds=r['timings']['T_request'],
             performance=performance(r),document_tokens=r['document_tokens'],document_bytes=r['document_bytes'],
             observed_container_depth=depth,compiler_warnings=r.get('compiler_warnings',[]),
             normalization_edits=r.get('normalization_edits',[]),backend_representation=r.get('backend_representation'),
             peak_cuda_allocated_bytes=r.get('peak_cuda_allocated_bytes'),
             peak_cuda_reserved_bytes=r.get('peak_cuda_reserved_bytes'),
             generated_tokens=r['work']['reasoning_generated']+r['work']['final_generated'],
             required_depth_estimate=r['task']['required_depth_estimate'],
             results_url='http://127.0.0.1:8771/?v=9#'+urlencode(dict(study=root.name,attempt=r['attempt_id']))))
    write('latest.json', dict(rows=rows))
    summaries = []
    for (phase,model,system), records in sorted(groups.items()):
        generated = [r for r in records if r['status'] not in ['unsupported_schema','runtime_failure']]
        valid = [r for r in records if r['status']=='valid']
        ts = sorted(r['timings']['T_request'] for r in generated)
        completed=[r for r in records if r['status'] in ['valid','json_error','schema_error']]
        metrics={}
        for label,subset in [('all_generated_attempts',generated),('valid_only',valid)]:
            metrics[label]={key:distribution(performance(r)[key] for r in subset) for key in
                ['reasoning_model_tokens_per_second','final_model_tokens_per_second',
                 'compile_inclusive_final_tokens_per_second','request_model_tokens_per_second']}
            metrics[label].update(request_seconds=distribution(r['timings']['T_request'] for r in subset),
                                  setup_seconds=distribution(r['timings']['T_setup'] for r in subset),
                                  reasoning_seconds=distribution(r['timings']['T_reason'] for r in subset),
                                  final_seconds=distribution(r['timings']['T_final'] for r in subset),
                                  document_tokens=distribution(r['document_tokens'] for r in subset),
                                  document_bytes=distribution(r['document_bytes'] for r in subset),
                                  peak_gpu_allocated_bytes=distribution(r.get('peak_cuda_allocated_bytes') for r in subset))
        summaries.append(dict(phase=phase,model=model,system=system,planned=len(records),valid=len(valid),
            statuses=dict(collections.Counter(r['status'] for r in records)),
            median_request_seconds=statistics.median(ts) if ts else None,
            p90_request_seconds=ts[max(0,math.ceil(.9*len(ts))-1)] if ts else None,
            valid_per_planned=len(valid)/len(records),
            valid_per_completed=len(valid)/len(completed) if completed else None,
            completion_rate=len(completed)/len(records),
            unsupported_fraction=sum(r['status']=='unsupported_schema' for r in records)/len(records),
            executable_schema_count=len({r['task_id'] for r in records if r['status'] not in ['unsupported_schema','runtime_failure']}),
            metrics=metrics,
            valid_documents_per_second=len(valid)/sum(r['timings']['T_request'] for r in records),
            total_setup_seconds=sum(r['timings']['T_setup'] for r in records),
            total_reasoning_seconds=sum(r['timings']['T_reason'] for r in records),
            total_final_seconds=sum(r['timings']['T_final'] for r in records)))
    cold_phase='pilot' if manifest['phase']=='pilot' else 'primary'
    primary_records=[r for r in raw if r['phase']==cold_phase and manifest.get('purpose')!='integration_smoke']
    blocks=collections.defaultdict(dict)
    matrix=[]
    for r in primary_records:
        blocks[(r['model'],r['task_id'],r['seed'])][r['system']]=r
        matrix.append(dict(model=r['model'],task_id=r['task_id'],system=r['system'],status=r['status'],
            required_depth_estimate=r['task']['required_depth_estimate'],
            potential_depth=r['task']['metrics'].get('max_data_depth'),
            observed_container_depth=container_depth(parse_document(r.get('evaluated_output',r['output']))) if r['status'] in ['valid','schema_error'] else None,
            schema_features=r['task']['metrics'],errors=r.get('errors',[]),
            compiler_warnings=r.get('compiler_warnings',[]),stop_reason=r.get('stop_reason')))
    paired={}
    failures=collections.Counter()
    families={'required':'missing_field','additionalProperties':'extra_field','type':'wrong_type',
              'enum':'enum_or_const','const':'enum_or_const','pattern':'string_constraint',
              'minLength':'string_constraint','maxLength':'string_constraint','uniqueItems':'uniqueness',
              'oneOf':'branch_logic','anyOf':'branch_logic','allOf':'branch_logic',
              'dependentRequired':'field_dependency','dependencies':'field_dependency',
              'minimum':'number_constraint','maximum':'number_constraint',
              'exclusiveMinimum':'number_constraint','exclusiveMaximum':'number_constraint',
              'minItems':'array_count','maxItems':'array_count'}
    for r in primary_records:
        if r['status']=='valid':
            continue
        if r['status'] in ['json_error','schema_error']:
            # Count attempts per top-level rule/path; nested validator context
            # remains in each saved error rather than double-counting failures.
            keys=set()
            for error in r.get('errors',[]):
                rule=error.get('validator',error.get('kind','unknown'))
                keys.add((r['status'],families.get(rule,rule),rule,json.dumps(error.get('path',[]))))
            failures.update(keys)
        else:
            reason=r.get('stop_reason',r['status'])
            category=('translation_or_frontend' if r['status']=='unsupported_schema' and r['system']=='lmql'
                      and ('translation' in reason or 'representation' in reason) else r['status'])
            failures[(r['status'],category,reason,'[]')]+=1
    for system in ['xgrammar','llguidance','lmql']:
        pairs=[(b['unconstrained'],b[system]) for b in blocks.values() if 'unconstrained' in b and system in b]
        both=[(a,b) for a,b in pairs if a['status']==b['status']=='valid']
        paired[system]=dict(pairs=len(pairs),
            wins=sum(a['status']!='valid' and b['status']=='valid' for a,b in pairs),
            losses=sum(a['status']=='valid' and b['status']!='valid' for a,b in pairs),
            both_valid=len(both),both_invalid=sum(a['status']!='valid' and b['status']!='valid' for a,b in pairs),
            valid_pair_request_ratio=distribution(b['timings']['T_request']/a['timings']['T_request'] for a,b in both),
            valid_pair_baseline_document_tokens=distribution(a['document_tokens'] for a,b in both),
            valid_pair_system_document_tokens=distribution(b['document_tokens'] for a,b in both))
    solved=sum(any(r['status']=='valid' for r in b.values()) for b in blocks.values())
    write('summary.json', dict(groups=summaries,primary='No warm or diagnostic rows improve primary accuracy',
        purpose=manifest.get('purpose'),cohort_phase=manifest['phase'],hardware=sorted({r['gpu'] for r in raw}),
        observed_union=dict(solved=solved,total=len(blocks),unsolved=len(blocks)-solved,
                            note='Observed union of measured outputs; not a deployable selector or capability ceiling'),
        paired_against_unconstrained=paired, schema_system_matrix=matrix))
    write('error_taxonomy.json',dict(
        note='Counts are attempts per top-level rule/path; an attempt may violate multiple rules.',
        rows=[dict(status=k[0],category=k[1],rule_or_stop_reason=k[2],instance_path=json.loads(k[3]),attempts=n)
              for k,n in sorted(failures.items())]))
    fields=['model','task','system','seed','phase','status','T_setup','T_reason','T_final','T_request','T_validate',
            'reasoning_generated','final_generated','document_tokens','document_bytes',
            'reasoning_model_tokens_per_second','final_model_tokens_per_second',
            'compile_inclusive_final_tokens_per_second','request_model_tokens_per_second',
            'peak_cuda_allocated_bytes','peak_cuda_reserved_bytes','required_depth_estimate','results_url']
    with (dest/'attempts.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for r,view in zip(raw,rows):
            writer.writerow(dict(model=r['model'],task=r['task_id'],system=r['system'],seed=r['seed'],phase=r['phase'],
                status=r['status'],**{k:r['timings'][k] for k in ['T_setup','T_reason','T_final','T_request','T_validate']},
                reasoning_generated=r['work']['reasoning_generated'],final_generated=r['work']['final_generated'],
                document_tokens=r['document_tokens'],document_bytes=r['document_bytes'],**performance(r),
                peak_cuda_allocated_bytes=r.get('peak_cuda_allocated_bytes'),peak_cuda_reserved_bytes=r.get('peak_cuda_reserved_bytes'),
                required_depth_estimate=r['task']['required_depth_estimate'],results_url=view['results_url']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    primary = [g for g in summaries if g['phase'] in ['primary','pilot']]
    statuses=['valid','schema_error','json_error','constraint_failure','reasoning_incomplete','incomplete','context_limit','unsupported_schema']
    colors=['#009e73','#d55e00','#cc79a7','#ad7345','#d7b25b','#56b4e9','#8c63ac','#b7bec5']
    fig,ax=plt.subplots(figsize=(13,7))
    bottom=[0]*len(primary)
    for status,color in zip(statuses,colors):
        counts=[g['statuses'].get(status,0) for g in primary]
        if any(counts):
            ax.bar(range(len(primary)),counts,bottom=bottom,label=status,color=color)
            bottom=[a+b for a,b in zip(bottom,counts)]
    ax.set_xticks(range(len(primary)),[g['model'].split('/')[-1]+'\n'+g['system'] for g in primary],rotation=60,ha='right',fontsize=8)
    ax.set(ylabel='Planned attempts',title='Reasoning on: original-schema conformance and separate failure types')
    ax.legend(loc='upper left',bbox_to_anchor=(1,1));fig.tight_layout()
    fig.savefig(dest/'performance.png',dpi=180);fig.savefig(dest/'performance.pdf');plt.close(fig)
    fig,(latency,tradeoff)=plt.subplots(1,2,figsize=(12,5))
    labels=[g['model'].split('/')[-1]+'\n'+g['system'] for g in primary]
    cache_timings=[]
    for i,g in enumerate(primary):
        cold=g['median_request_seconds']
        if cold is not None:
            label=g['system'] if len({r['model'] for r in primary})==1 else g['model'].split('/')[-1]+' / '+g['system']
            tradeoff.scatter(cold,100*g['valid_per_planned'],s=75,label=label)
        pairs=cache_timing_pairs(raw,g['model'],g['system'])
        if pairs:
            matched_cold=distribution(a['timings']['T_request'] for a,b in pairs)
            matched_warm=distribution(b['timings']['T_request'] for a,b in pairs)
            latency.bar(i-.16,matched_cold['median'],width=.32,color='#0072b2',label='Cold' if i==0 else None)
            latency.bar(i+.16,matched_warm['median'],width=.32,color='#009e73',label='Warm' if i==0 else None)
            cache_timings.append(dict(model=g['model'],system=g['system'],pairs=len(pairs),
                task_ids=sorted({a['task_id'] for a,b in pairs}),cold=matched_cold,warm=matched_warm))
    write('cache_timing.json',dict(note='Same task and seed in both bars; unsupported pairs excluded. New generations, not repairs.',groups=cache_timings))
    latency.set_xticks(range(len(labels)),labels,rotation=45,ha='right',fontsize=8)
    latency.set(ylabel='Median request seconds',title='Cold vs warm: matched schemas only\nReasoning + final; unsupported pairs excluded')
    latency.legend()
    tradeoff.set(xlabel='Median cold request seconds among generated attempts',ylabel='Valid / all planned attempts (%)',
                 title='Conformance versus delivered latency',ylim=(-5,105))
    tradeoff.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(dest/'timing.png',dpi=180);fig.savefig(dest/'timing.pdf');plt.close(fig)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--validate-only',action='store_true')
    args=p.parse_args()
    result=validate(args.run_dir) if args.validate_only else analyze(args.run_dir)
    print(json.dumps(result,indent=2))
    if not result['passed']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
