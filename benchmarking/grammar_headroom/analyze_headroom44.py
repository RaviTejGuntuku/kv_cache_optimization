"""Mac-only verification and easier/stress reports for the single-pass Vista study."""
import argparse
import collections
import csv
import json
from pathlib import Path
import statistics
from urllib.parse import urlencode

from .analyze_structured_generation import analyze, verify


def report(root):
    verify(root)
    rows = [json.loads(p.read_text()) for p in (root/'raw').glob('*/final.json')]
    manifest = json.loads((root/'run_manifest.json').read_text())
    assert manifest['cohort']=='headroom44-single-pass-v1'
    assert {r['system'] for r in rows}=={'unconstrained','xgrammar','llguidance'}
    assert {r['phase'] for r in rows}==({'pilot'} if manifest['phase']=='pilot' else {'primary'})
    for row in rows:
        components = row['timings']['instrumented_components']
        assert components['gpu_event_pairs']==row['work']['model_forward_calls']
        gpu_seconds = sum(v for k,v in components.items() if k.endswith('_gpu_seconds'))
        assert 0 <= gpu_seconds <= row['timings']['T_reason']+row['timings']['T_final']+.1
        for call in row['calls']:
            if call.get('finish_reason') is not None:
                assert call['prefill_wall_seconds']>=0 and call['decode_wall_seconds']>=0
                assert call['time_to_first_token_seconds']>=call['prefill_wall_seconds']
    analyze(root)
    groups = []
    for key in sorted({(r['model'],r['task']['cohort'],r['system']) for r in rows}):
        own = [r for r in rows if (r['model'],r['task']['cohort'],r['system'])==key]
        generated = [r for r in own if r['status']!='unsupported_schema']
        groups.append(dict(model=key[0],cohort=key[1],system=key[2],assigned=len(own),
            statuses=dict(collections.Counter(r['status'] for r in own)),
            valid=sum(r['status']=='valid' for r in own),
            median_request_seconds=statistics.median(r['timings']['T_request'] for r in generated) if generated else None,
            total_request_seconds=sum(r['timings']['T_request'] for r in own)))
    dest = root/'analysis'
    (dest/'cohort_summary.json').write_text(json.dumps(dict(groups=groups,timing_checks_passed=True),indent=2)+'\n')
    columns = ['model','task','cohort','stratum','mode','status','setup_wall_seconds','compiler_wall_seconds',
               'reasoning_wall_seconds','final_wall_seconds','prefill_wall_seconds','decode_wall_seconds','request_wall_seconds',
               'reasoning_prefill_gpu_seconds','reasoning_decode_gpu_seconds','final_prefill_gpu_seconds','final_decode_gpu_seconds',
               'mask_host_seconds','accept_host_seconds','prefill_input_tokens','decode_input_tokens',
               'reasoning_tokens','final_tokens','results_url']
    with (dest/'stage_timings.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for r in rows:
            t,w=r['timings'],r['work'];c=t['instrumented_components']
            writer.writerow(dict(model=r['model'],task=r['task_id'],cohort=r['task']['cohort'],
                stratum=r['task'].get('stratum','stress'),mode=r['system'],status=r['status'],
                setup_wall_seconds=t['T_setup'],compiler_wall_seconds=t.get('compiler'),
                reasoning_wall_seconds=t['T_reason'],final_wall_seconds=t['T_final'],
                prefill_wall_seconds=t['prefill_wall_seconds'],decode_wall_seconds=t['decode_wall_seconds'],
                request_wall_seconds=t['T_request'],
                **{k:c.get(k,0.) for k in columns if k.endswith('_gpu_seconds') or k in ['mask_host_seconds','accept_host_seconds']},
                prefill_input_tokens=w['prefill_input_tokens'],decode_input_tokens=w['decode_input_tokens'],
                reasoning_tokens=w['reasoning_generated'],final_tokens=w['final_generated'],
                results_url='http://127.0.0.1:8771/?v=44#'+urlencode(dict(study=root.name,attempt=r['attempt_id']))))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    models=list(dict.fromkeys(c['model'] for c in manifest['planned_cells']))
    fig,axes=plt.subplots(len(models),2,figsize=(13,3*len(models)),squeeze=False)
    modes=['unconstrained','xgrammar','llguidance']
    categories=['valid','schema_error','json_error','reasoning_incomplete','incomplete','unsupported_schema']
    colors=['#16856b','#dc8c32','#ad5795','#bca348','#609dca','#b7bec5']
    for i,model in enumerate(models):
        for j,cohort in enumerate(['easier','stress']):
            ax=axes[i,j]
            for x,mode in enumerate(modes):
                counts=collections.Counter('incomplete' if r['status']=='context_limit' else r['status']
                    for r in rows if r['model']==model and r['task']['cohort']==cohort and r['system']==mode)
                bottom=0
                for status,color in zip(categories,colors):
                    n=counts[status]
                    if n:
                        ax.bar(x,n,bottom=bottom,color=color)
                        ax.text(x,bottom+n/2,str(n),ha='center',va='center')
                    bottom+=n
            ax.set_title(model.split('/')[-1]+' · '+cohort)
            ax.set_xticks(range(3),['Unconstrained','XGrammar','llguidance'])
            ax.set_ylabel('Assigned schemas');ax.set_ylim(0,24 if manifest['phase']=='full' else 8)
            ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Single-pass conformance · reasoning on · '+manifest['phase'],fontsize=15)
    fig.legend(handles=[Patch(color=c,label=k.replace('_',' ')) for k,c in zip(categories,colors)],
               loc='upper center',bbox_to_anchor=(.5,.96),ncol=3,frameon=False)
    fig.tight_layout(rect=(0,0,1,.91))
    for suffix in ['png','pdf']:fig.savefig(dest/('cohort_performance.'+suffix),dpi=180)
    for suffix in ['png','pdf']:fig.savefig(dest/('performance.'+suffix),dpi=180)
    plt.close(fig)
    return groups


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(dict(groups=len(report(args.run_dir)),run=str(args.run_dir))))
