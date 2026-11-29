"""Verify raw schema-study artifacts, recompute outcomes, publish locally to viewer."""
import argparse
import collections
import csv
import json
from pathlib import Path
from urllib.parse import urlencode

from benchmarking.setup.finalize_headroom_results import _inventory
from .schema_stress_protocol import parse_json, score, strip_fences


def generation_hashes(hashes):
    administrative={'schema_stress_pipeline.py','schema_stress_runpod.py',
                    'schema_stress_parallel.py','schema_stress_merge.py'}
    return {name:value for name,value in hashes.items() if name not in administrative}


def instance_depth(value):
    children=value.values() if isinstance(value,dict) else value if isinstance(value,list) else []
    return max((1+instance_depth(child) for child in children),default=0)


def validate(root):
    manifest = json.loads((root/'run_manifest.json').read_text())
    planned = {r['attempt_id']:r for r in manifest['planned_cells']}
    paths = list((root/'raw').glob('*/final.json'))
    records = [json.loads(p.read_text()) for p in paths]
    checks = dict(completed_manifest='finished_at' in manifest,
                  complete_grid=len(records)==len(planned),
                  unique_ids=len({r['attempt_id'] for r in records})==len(records),
                  expected_cells={r['attempt_id'] for r in records}==set(planned),
                  attention_disabled=manifest['attention_recording'] is False,
                  no_runtime_failures=all(r['status'] not in ['runtime_failure','compiler_failure'] for r in records),
                  reasoning_boundaries=all(r['status']=='unsupported_schema' or bool(r['reasoning']) for r in records),
                  token_budgets=all(r['reasoning_tokens']<=manifest['budgets']['reasoning'] and r['final_tokens']<=manifest['budgets']['final'] for r in records),
                  scoring_recomputes=True, exact_conditions=True)
    for row in records:
        expected = planned[row['attempt_id']]
        checks['exact_conditions'] &= all(row[k]==expected[k] for k in ['model','task','setting'])
        if row['status'] in ['valid', 'schema_error', 'escape_value_error']:
            recomputed = score(row['output'], row['schema'])
            for key,value in recomputed.items():
                if key=='errors':
                    # Validators may traverse additional-property sets in hash
                    # order. Keep every diagnostic, but ignore list ordering.
                    canonical=lambda errors:collections.Counter(json.dumps(e,sort_keys=True) for e in errors)
                    same=canonical(row.get(key,[]))==canonical(value)
                else:
                    same=row.get(key)==value
                checks['scoring_recomputes'] &= same
    return dict(passed=all(checks.values()), checks=checks, planned=len(planned),
                records=len(records), statuses=dict(collections.Counter(r['status'] for r in records)))


def verify(root):
    expected = json.loads((root/'artifact_inventory.json').read_text())['files']
    if _inventory(root) != expected:
        raise ValueError('Raw artifacts differ from Vista inventory; analysis blocked')
    report = validate(root)
    if not report['passed']:
        raise ValueError('Study validation failed: '+json.dumps(report))
    return report


def analyze(root):
    report = verify(root)
    dest = root/'analysis'
    dest.mkdir(exist_ok=True)
    manifest = json.loads((root/'run_manifest.json').read_text())
    rows = []
    for path in sorted((root/'raw').glob('*/final.json')):
        r = json.loads(path.read_text())
        completed = r['status'] in ['valid','schema_error','escape_value_error']
        row = dict(attempt_id=r['attempt_id'], phase=manifest['phase'], selected_latest=True,
                   condition=dict(model=r['model'], task_id=r['task']['task_id'], prompt=r['prompt'], schema=r['schema'],
                                  output_mode='harness-filled' if r['setting']['structure'] else 'organic',
                                  constraint_engine='llguidance' if r['setting']['constrained'] else 'none',
                                  policy='full_kv', retention=1, context_label='full context; reasoning on'),
                   benchmark=r['task']['source'], completion='complete' if completed else r['status'],
                   status=r['status'], output=r['output'], normalized_output=strip_fences(r['output']),
                   json_syntax_ok=r.get('json_syntax_ok'), schema_ok=r.get('schema_ok'),
                   bfcl_task_ok=None, success=r['status']=='valid', errors=r.get('errors',[]),
                   reasoning=r['reasoning'], decisions=r['decisions'],
                   calls=[{k:v for k,v in call.items() if k!='input_ids'} for call in r['calls']],
                   trace_available=False, seconds=r['seconds'], generated_tokens=r['generated_tokens'],
                   reasoning_mode=r.get('reasoning_mode'), source_record=str(path.relative_to(root)))
        row['structure_policy']=r.get('structure_policy')
        row['partial_instance']=r.get('partial_instance')
        row['instance_depth']=instance_depth(parse_json(r['output'])) if r.get('json_syntax_ok') else None
        row['required_depth_estimate']=r['task']['required_depth_estimate']
        row['potential_depth']='unbounded' if r['task']['metrics']['recursive'] else r['task']['metrics']['max_data_depth']
        row['results_url']='http://127.0.0.1:8771/?v=2#'+urlencode(dict(study=root.name,attempt=r['attempt_id']))
        rows.append(row)
    (dest/'latest.json').write_text(json.dumps(dict(rows=rows),ensure_ascii=True)+'\n')
    (dest/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row['condition']['model']['id'],row['condition']['output_mode'],row['condition']['constraint_engine'])].append(row)
    summaries = []
    for (model, structure, decoder), rs in sorted(groups.items()):
        valid=sum(r['success'] for r in rs)
        completed=sum(r['completion']=='complete' for r in rs)
        supported=sum(r['status']!='unsupported_schema' for r in rs)
        summaries.append(dict(model=model, output_mode=structure, decoder=decoder, planned=len(rs),
                              valid=valid, valid_per_planned=valid/len(rs),
                              generated_final=completed, valid_per_generated_final=valid/completed if completed else None,
                              supported=supported, schema_support_fraction=supported/len(rs),
                              statuses=dict(collections.Counter(r['status'] for r in rs)),
                              schema_error_keywords=dict(collections.Counter(
                                  e.get('validator',e.get('kind','unknown')) for r in rs
                                  if r['status']=='schema_error' for e in r['errors'])),
                              seconds=sum(r['seconds'] for r in rs)))
    depth_groups=collections.defaultdict(list)
    for r in rows:
        c=r['condition']
        depth_groups[(r['required_depth_estimate'],c['output_mode'],c['constraint_engine'])].append(r)
    by_depth=[dict(required_depth_estimate=d,output_mode=mode,decoder=decoder,planned=len(rs),
                   valid=sum(r['success'] for r in rs),statuses=dict(collections.Counter(r['status'] for r in rs)))
              for (d,mode,decoder),rs in sorted(depth_groups.items())]
    (dest/'summary.json').write_text(json.dumps(dict(phase=manifest['phase'], groups=summaries,by_required_depth=by_depth),indent=2)+'\n')
    fields=['model','task','configuration','status','schema_ok','required_depth_estimate','potential_depth','instance_depth','seconds','generated_tokens','results_url']
    with (dest/'attempts.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in rows:
            c=r['condition'];writer.writerow(dict(model=c['model']['id'],task=c['task_id'],
                configuration=c['output_mode']+' / '+c['constraint_engine'],status=r['status'],schema_ok=r['schema_ok'],instance_depth=r['instance_depth'],
                required_depth_estimate=r['required_depth_estimate'],potential_depth=r['potential_depth'],
                seconds=r['seconds'],generated_tokens=r['generated_tokens'],results_url=r['results_url']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    statuses=['valid','schema_error','escape_value_error','incomplete','filler_control_failure','unsupported_schema']
    colors=['#009e73','#d55e00','#e69f00','#56b4e9','#cc79a7','#999999']
    fig,ax=plt.subplots(figsize=(12,7))
    bottom=[0]*len(summaries)
    for status,color in zip(statuses,colors):
        values=[g['statuses'].get(status,0) for g in summaries]
        if any(values):
            ax.bar(range(len(summaries)),values,bottom=bottom,label=status,color=color)
            bottom=[a+b for a,b in zip(bottom,values)]
    ax.set_xticks(range(len(summaries)),[g['model'].split('/')[-1]+'\n'+g['output_mode']+'\n'+g['decoder'] for g in summaries],rotation=65,ha='right',fontsize=8)
    ax.set(ylabel='First-attempt cases',title='Schema correctness — reasoning on; operational outcomes separated')
    ax.legend(loc='upper left',bbox_to_anchor=(1,1));fig.tight_layout()
    fig.savefig(dest/'performance.png',dpi=180);fig.savefig(dest/'performance.pdf');plt.close(fig)
    (dest/'README.md').write_text('# First-attempt schema results\n\n'+
        f"Phase: {manifest['phase']}. {len(rows)} planned cells. Validation passed.\n\n"+
        'See `attempts.csv` for direct website links and `summary.json` for counts. '+
        'Unsupported schemas remain in the denominator. No retries, repair or attention recording. '+
        f"{len({r['condition']['task_id'] for r in rows})} observed schemas and one attempt per condition; selected-suite evidence, not a broad benchmark ranking.\n")
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir',type=Path,required=True)
    ap.add_argument('--write-validation',action='store_true')
    args=ap.parse_args()
    if args.write_validation:
        report=validate(args.run_dir)
        (args.run_dir/'pilot_validation.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))
        if not report['passed']:
            raise SystemExit(1)
    else:
        print(json.dumps(analyze(args.run_dir),indent=2))


if __name__=='__main__':
    main()
