"""Local report for frozen feature60 comparisons; no rescoring or GPU access."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from html import escape
import json
import math
from pathlib import Path
import shutil
from statistics import mean
from urllib.parse import quote

from experiments.analysis.gepa_prompt_report import details, page, text

ROOT=Path('experiments/results/20261130_feature60_comparison')


def read(path):
    return json.loads(path.read_text())


def numeric_mean(rows,key):
    values=[r.get('timing',{}).get(key) for r in rows]
    values=[v for v in values if isinstance(v,(int,float)) and not isinstance(v,bool)]
    return dict(mean=mean(values) if values else None,n=len(values))


def mask_aggregates(metrics):
    """Keep scalar summaries, leaving per-token traces in raw/detail artifacts."""
    if not isinstance(metrics,dict):
        return None
    return {key:value for key,value in metrics.items() if not isinstance(value,(list,dict))}


def paired_latency(rows):
    cells={(r['id'],r['condition'],r['repetition'],r['system']):r for r in rows}
    result=[]
    for condition in ('cold','resident'):
        pairs=[]
        for r in rows:
            if r['system']!='ours' or r['condition']!=condition:
                continue
            baseline=cells.get((r['id'],condition,r['repetition'],'xgrammar_ordered'))
            if not baseline or any(x['schema'] is not True or x['status']!='valid_completion' for x in (r,baseline)):
                continue
            ours=r['timing'].get('output_latency_seconds');xgrammar=baseline['timing'].get('output_latency_seconds')
            if not all(isinstance(t,(int,float)) and not isinstance(t,bool) and math.isfinite(t) and t>0 for t in (ours,xgrammar)):
                continue
            pairs.append(dict(id=r['id'],repetition=r['repetition'],ours_seconds=ours,xgrammar_seconds=xgrammar))
        result.append(dict(condition=condition,paired_cells=len(pairs),distinct_tasks=len({p['id'] for p in pairs}),
            ours_mean=mean(p['ours_seconds'] for p in pairs) if pairs else None,
            xgrammar_mean=mean(p['xgrammar_seconds'] for p in pairs) if pairs else None,
            ours_faster=sum(p['ours_seconds']<p['xgrammar_seconds'] for p in pairs),
            ties=sum(p['ours_seconds']==p['xgrammar_seconds'] for p in pairs),pairs=pairs))
    return result


def token_counts(raw):
    # Missing measurements remain missing; structural JSON emitted outside model
    # calls is not included in inserted_tokens for our semantic-question backend.
    return {k:raw.get(k) if isinstance(raw.get(k),int) and not isinstance(raw.get(k),bool) and raw[k]>=0 else None
            for k in ('sampled_tokens','inserted_tokens','generated_tokens')}


def paired_tokens(rows):
    cells={(r['id'],r['condition'],r['repetition'],r['system']):r for r in rows}
    groups=[]
    for condition in ('cold','resident'):
        pairs=[]
        for r in rows:
            if r['system']!='ours' or r['condition']!=condition:continue
            x=cells.get((r['id'],condition,r['repetition'],'xgrammar_ordered'))
            if x is None or any(v['status']!='valid_completion' or v['schema'] is not True for v in (r,x)):continue
            if any(v.get('tokens',{}).get('sampled_tokens') is None for v in (r,x)):continue
            pairs.append(dict(id=r['id'],repetition=r['repetition'],ours=r['tokens'],xgrammar=x['tokens']))
        metrics={}
        for system in ('ours','xgrammar'):
            metrics[system]={}
            for key in ('sampled_tokens','inserted_tokens','generated_tokens'):
                values=[p[system][key] for p in pairs if p[system].get(key) is not None]
                metrics[system][key]=dict(total=sum(values) if values else None,mean=mean(values) if values else None,n=len(values))
        ours=metrics['ours']['sampled_tokens']['total'];x=metrics['xgrammar']['sampled_tokens']['total']
        groups.append(dict(condition=condition,paired_cells=len(pairs),metrics=metrics,
            sampled_reduction_percent=100*(1-ours/x) if x else None,
            ours_fewer=sum(p['ours']['sampled_tokens']<p['xgrammar']['sampled_tokens'] for p in pairs),pairs=pairs))
    return groups


def plot_report(report,out,slug):
    if not report['rows']:return ''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    colors=['#187f71','#506eab']
    for ri,condition in enumerate(('cold','resident')):
        groups=[next((g for g in report['groups'] if g['system']==sy and g['condition']==condition),None) for sy in ('ours','xgrammar_ordered')]
        valid=[g['schema_pass'] if g else 0 for g in groups]
        axes[ri,0].bar(['Ours','XGrammar'],valid,color=colors)
        axes[ri,0].set_title(condition+' · schema-valid completions')
        axes[ri,0].set_ylabel('Documents / scheduled tasks')
        axes[ri,0].set_ylim(0,max([g['scheduled'] for g in groups if g]+[1])*1.12)
        for j,g in enumerate(groups):
            if g:axes[ri,0].text(j,valid[j],f"{valid[j]}/{g['scheduled']}",ha='center',va='bottom')
        timing=next(x for x in report['paired_latency'] if x['condition']==condition)
        tokens=next(x for x in report['paired_tokens'] if x['condition']==condition)
        for ci,vals,title,ylabel in [(1,[timing['ours_mean'],timing['xgrammar_mean']],f"Matched output latency (n={timing['paired_cells']})",'Mean seconds; validation excluded'),
            (2,[tokens['metrics'][sy]['sampled_tokens']['mean'] for sy in ('ours','xgrammar')],f"Matched model-generated tokens (n={tokens['paired_cells']})",'Mean sampled tokens per document')]:
            ax=axes[ri,ci];ax.set_title(title);ax.set_ylabel(ylabel)
            for j,val in enumerate(vals):
                if val is not None:
                    ax.bar(j,val,color=colors[j]);ax.text(j,val,f'{val:.1f}',ha='center',va='bottom')
            ax.set_xticks([0,1],['Ours','XGrammar']);ax.margins(y=.2)
    fig.suptitle(report['manifest']['model']+' · '+report['phase']+' · reasoning off',fontsize=16)
    fig.text(.5,-.035,'Matched comparisons include only pairs where both systems completed schema-valid. All scheduled outcomes remain in tables.\nTokens count model choices across hole answers; deterministic document structure is not counted as model-generated.',ha='center',fontsize=10)
    name=slug+'-comparison.png';fig.savefig(out/name,dpi=140,bbox_inches='tight');fig.savefig(out/(slug+'-comparison.svg'),bbox_inches='tight');plt.close(fig)
    return '<p><a href="/feature60-report/'+slug+'-comparison.svg">Download vector figure</a></p><img style="max-width:100%" src="/feature60-report/'+name+'" alt="Schema-valid completion, latency and generated-token comparison">'


def plot_all_models(reports,out):
    """One shared token axis for all four main-study models; never pool pilots."""
    names=[('Qwen/Qwen3-8B','Qwen3-8B'),('Qwen/Qwen3-14B','Qwen3-14B'),
           ('mistralai/Mistral-7B-Instruct-v0.3','Mistral-7B'),
           ('mistralai/Mistral-Nemo-Instruct-2407','Mistral-Nemo-12B')]
    selected=[]
    for model,label in names:
        matches=[r for r in reports if r.get('phase')=='MAIN' and r['manifest']['model']==model]
        if len(matches)!=1:return ''
        pairs=next(p for p in matches[0]['paired_tokens'] if p['condition']=='resident')
        selected.append((label,pairs))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,5.5),layout='constrained')
    for j,(system,label,color) in enumerate((('ours','Ours','#187f71'),('xgrammar','XGrammar','#506eab'))):
        for i,(_,pair) in enumerate(selected):
            value=pair['metrics'][system]['sampled_tokens']['mean']
            if value is None:continue
            bar=ax.bar(i+(j-.5)*.34,value,width=.32,color=color,label=label if i==0 else None)
            ax.bar_label(bar,fmt='%.1f',padding=4,fontsize=12)
    ax.set_xticks(range(4),[f"{name}\n{p['paired_cells']} matched tasks" for name,p in selected])
    ax.set_ylabel('Mean model-generated tokens per document')
    ax.set_title('Generated token consumption · all four models\nLatest completed 60-task study · reasoning off',fontsize=16,pad=15)
    ax.legend(frameon=False,ncol=2,loc='upper left');ax.margins(y=.25)
    ax.spines[['top','right']].set_visible(False)
    fig.text(.5,-.055,'Both systems must complete schema-valid on the same task. Model-selected tokens include all hole answers.\nDeterministic insertions and input tokens excluded. Cached results shown; cold token counts are identical in this run.',ha='center',fontsize=10)
    for ext in ('png','svg'):fig.savefig(out/('all-models-tokens.'+ext),dpi=160,bbox_inches='tight')
    plt.close(fig)
    return '<section id="all-models-tokens"><h2>All four models · generated token consumption</h2><img style="max-width:100%" src="/feature60-report/all-models-tokens.png" alt="All four models on one axis: ours versus XGrammar token consumption"><p><a href="/feature60-report/all-models-tokens.svg">Download vector figure</a></p></section>'


def summarize(directory):
    manifest=read(directory/'manifest.json')
    reviews=read(directory/'source_review.json').get('decisions',[]) if (directory/'source_review.json').exists() else []
    rows=[];seen=set()
    for path in sorted(directory.glob('rep-*/evaluations/*.json')):
        r=read(path);key=(r['id'],r['system'],r['condition'],r['repetition'])
        if key in seen:raise ValueError('Duplicate experiment cell: '+str(key))
        seen.add(key)
        if r['id'] not in manifest['tasks'] or r['system'] not in manifest['systems']:
            raise ValueError('Unexpected task/system: '+str(path))
        if r.get('model')!=manifest.get('model'):raise ValueError('Model identity mismatch: '+str(path))
        matches=[d for d in reviews if d.get('task_id')==r['id'] and d.get('raw_result_sha256')==hashlib.sha256(path.read_bytes()).hexdigest()]
        reviewed=matches[0].get('decision') if len(matches)==1 else None
        rows.append(dict(id=r['id'],system=r['system'],condition=r['condition'],repetition=r['repetition'],
                         status=r['status'],schema=r.get('schema_valid'),semantic=r.get('semantic_score',{}).get('passed'),
                         reviewed=reviewed,timing=r.get('timing',{}),cpu_memory=r.get('cpu_memory'),
                         gpu_memory=r.get('gpu_memory'),tokens=token_counts(r),mask_metrics=mask_aggregates(r.get('mask_metrics')),source=str(path)))
    groups=[]
    for system in manifest['systems']:
        conditions=['uncached'] if system=='unconstrained' else ['cold','resident']
        for condition in conditions:
            selected=[r for r in rows if r['system']==system and r['condition']==condition]
            scheduled=len(manifest['tasks'])*manifest['repetitions']
            completed=[r for r in selected if r['status']=='valid_completion' and r['schema'] is True]
            groups.append(dict(system=system,condition=condition,scheduled=scheduled,observed=len(selected),pending=scheduled-len(selected),
                schema_pass=sum(r['schema'] is True for r in selected),schema_fail=sum(r['schema'] is False for r in selected),
                semantic_pass=sum(r['semantic'] is True for r in selected),semantic_fail=sum(r['semantic'] is False for r in selected),
                semantic_unknown=sum(r['semantic'] is None for r in selected),
                joint_pass=sum(r['schema'] is True and r['semantic'] is True for r in selected),
                reviewed_pass=sum(r['reviewed']=='pass' for r in selected),reviewed_fail=sum(r['reviewed']=='fail' for r in selected),
                reviewed_unknown=sum(r['reviewed'] not in ('pass','fail') for r in selected),
                outcomes=dict(Counter(r['status'] for r in selected)),
                timing={k:numeric_mean(completed,k) for k in ('schema_preparation_seconds','resident_request_seconds','output_latency_seconds','semantic_scoring_seconds')}))
    return dict(manifest=manifest,groups=groups,rows=rows,paired_latency=paired_latency(rows),paired_tokens=paired_tokens(rows))


def build(root, live=False):
    out=root/'report';out.mkdir(parents=True,exist_ok=True)
    manifests=[p for p in sorted(root.rglob('manifest.json')) if not p.is_relative_to(out) and read(p).get('protocol') in {'feature60-v1','feature60-short-context-v1'}]
    reports=[]
    def urls(html):
        return html.replace('/feature60-report/','/feature60-live-report/').replace('/feature60-results','/feature60-live-results') if live else html
    def link(path,label):
        relative=path.relative_to(root);target=out/'raw'/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        return '<a href="/feature60-report/raw/'+quote(relative.as_posix())+'">'+escape(label)+'</a>'
    body='<section class="notice"><h2>Feature60 · schema conformance and semantics</h2><p>Single scheduled repetition per cell unless a manifest explicitly says otherwise. Cold preparation and resident artifact reuse are separate conditions; each document starts with fresh KV. No failed-cell retries.</p><p>Primary output latency excludes validation and semantic scoring. Semantic counts are saved automatic scores, not source-reviewed correctness. Reviewed counts require an actual overlay matching the exact raw-result hash. Pending cells are not failures.</p><p>Mean timing below uses schema-valid completed documents only, with sample counts. Different acceptance sets make these descriptive means unpaired; no speedup claim is inferred.</p></section>'
    body+='<p>Report generated '+datetime.now(timezone.utc).isoformat()+'. <a href="/feature60-report/summary.json">Download summary</a></p>'
    if not manifests:body+='<section>No experiment manifests synced yet. Results pending; no denominator inferred.</section>'
    for mp in manifests:
        report=summarize(mp.parent);report['phase']='PILOT' if 'pilot' in mp.parent.relative_to(root).parts else 'MAIN' if 'main' in mp.parent.relative_to(root).parts else 'UNSPECIFIED PHASE';reports.append(report);m=report['manifest']
        body+='<section><h2>'+report['phase']+' · '+escape(m['model'])+' · '+escape(mp.parent.relative_to(root).as_posix())+'</h2><p>'+link(mp,'Exact manifest')+' · '+str(m['repetitions'])+' repetition(s) · reasoning '+str(m.get('reasoning'))+'</p>'
        body+=plot_report(report,out,hashlib.sha256(str(mp.relative_to(root)).encode()).hexdigest()[:16])
        body+='<div class="scroll"><table><tr><th>System / cache</th><th>Observed / scheduled</th><th>Schema pass / fail</th><th>Automatic semantic pass / fail / unknown</th><th>Joint pass</th><th>Reviewed pass / fail / unknown</th><th>Mean preparation</th><th>Mean request</th><th>Mean output latency</th></tr>'
        for g in report['groups']:
            values=[g['system']+' / '+g['condition'],f"{g['observed']} / {g['scheduled']}",f"{g['schema_pass']} / {g['schema_fail']}",f"{g['semantic_pass']} / {g['semantic_fail']} / {g['semantic_unknown']}",g['joint_pass'],f"{g['reviewed_pass']} / {g['reviewed_fail']} / {g['reviewed_unknown']}"]
            for k in ('schema_preparation_seconds','resident_request_seconds','output_latency_seconds'):
                t=g['timing'][k];values.append('Not recorded' if t['mean'] is None else f"{t['mean']:.3f}s (n={t['n']})")
            body+='<tr>'+''.join('<td>'+text(v)+'</td>' for v in values)+'</tr>'
        body+='</table></div>'+details('Rejections, errors, deadlines and other outcomes by setting',[{k:g[k] for k in ('system','condition','pending','outcomes')} for g in report['groups']])
        body+='<h3>Matched schema-valid latency · this model and phase only</h3><p>Both methods must finish schema-valid on the same task, cache condition and repetition. Semantic validity is not required for this timing subset. Pilot and main are never pooled.</p><table><tr><th>Cache</th><th>Pairs / distinct tasks</th><th>Ours mean</th><th>XGrammar mean</th><th>Ours faster / ties</th></tr>'
        for pair in report['paired_latency']:
            values=[pair['condition'],f"{pair['paired_cells']} / {pair['distinct_tasks']}",
                    'Not available' if pair['ours_mean'] is None else f"{pair['ours_mean']:.3f}s",
                    'Not available' if pair['xgrammar_mean'] is None else f"{pair['xgrammar_mean']:.3f}s",
                    f"{pair['ours_faster']} / {pair['ties']}"]
            body+='<tr>'+''.join('<td>'+text(v)+'</td>' for v in values)+'</tr>'
        body+='</table>'+details('Exact paired task timings',report['paired_latency'])
        body+='<h3>Token consumption · matched schema-valid documents</h3><p>Sampled tokens are model-selected output tokens, summed across all hole answers for ours. XGrammar inserted tokens are forced spans fed into its model context without sampling. Our semantic-question runtime constructs JSON structure outside model calls, so its inserted-token counter does not measure that structural output. Generated-call tokens = sampled plus inserted when both are recorded; this is not a tokenizer count of the final JSON document. EOS/answer-protocol tokens are included. Input/prefill tokens are a separate cost. Missing counts are never treated as zero.</p><table><tr><th>Cache</th><th>Matched pairs</th><th>Ours sampled / forced</th><th>XGrammar sampled / forced</th><th>Sampled reduction</th><th>Tasks with fewer sampled tokens</th></tr>'
        for tok in report['paired_tokens']:
            def sums(system):
                m=tok['metrics'][system]
                return str(m['sampled_tokens']['total'])+' / '+str(m['inserted_tokens']['total'])
            reduction=tok['sampled_reduction_percent']
            vals=[tok['condition'],tok['paired_cells'],sums('ours'),sums('xgrammar'),'Not recorded' if reduction is None else f'{reduction:.1f}%',tok['ours_fewer']]
            body+='<tr>'+''.join('<td>'+text(v)+'</td>' for v in vals)+'</tr>'
        body+='</table>'+details('Exact paired token counts',report['paired_tokens'])
        body+=details('Configuration and measurement identity',{k:v for k,v in m.items() if k!='source_hashes'})
        body+='<h3>Per-task results and measurements</h3><div class="scroll"><table><tr><th>Task</th><th>System / cache</th><th>Outcome</th><th>Schema</th><th>Semantic</th><th>Latency excluding validation</th><th>Sampled / inserted / generated-call tokens</th><th>Evidence</th></tr>'
        for r in report['rows']:
            path=Path(r['source']);raw=read(path);slug=hashlib.sha256(str(path.relative_to(root)).encode()).hexdigest()[:20]+'.html'
            content='<p>'+link(path,'Exact raw result')+'</p>'
            preparation=raw.get('artifact_preparation_record')
            if preparation:
                prep_path=(mp.parent/preparation).resolve()
                if prep_path.is_relative_to(mp.parent.resolve()) and prep_path.is_file():
                    content+=details('Artifact preparation record',read(prep_path))
            disk=mp.parent/'disk-checks'/f"{r['id']}__{r['system']}.json"
            content+=details('Disk load / artifact size measurements',read(disk) if disk.exists() else 'Not recorded')
            for key in ('schema','original_input','output','partial_output','semantic_score','validation_errors','error','preparation_failure','preparation','timing','cpu_memory','cpu_memory_scope','validation_cpu_memory','gpu_memory','mask_metrics','sampled_tokens','inserted_tokens','generated_tokens'):
                content+=details(key,raw.get(key,'Not recorded'))
            if r['reviewed']:content+=details('Source-reviewed decision',r['reviewed'])
            for index,call in enumerate(raw.get('calls',[])):
                content+=details('Call '+str(index+1)+' · prompt',call.get('input_text',call.get('prompt','Not recorded')))
                content+=details('Call '+str(index+1)+' · output',call.get('text',call.get('output','Not recorded')))
                content+=details('Call '+str(index+1)+' · mask mass',call.get('mask_metrics','Not recorded'))
            (out/slug).write_text(urls(page(r['id']+' · '+r['system']+' / '+r['condition'],content).replace('/gepa-results','/feature60-results').replace('GEPA overview','Feature60 overview')))
            values=[r['id'],r['system']+' / '+r['condition'],r['status'],r['schema'],r['semantic'],r['timing'].get('output_latency_seconds','Not recorded'),' / '.join(str(r['tokens'][k]) if r['tokens'][k] is not None else 'Not recorded' for k in ('sampled_tokens','inserted_tokens','generated_tokens'))]
            body+='<tr>'+''.join('<td>'+text(v)+'</td>' for v in values)+'<td><a href="/feature60-report/'+slug+'">Output, prompts, memory + masks</a></td></tr>'
        body+='</table></div></section>'
    (out/'summary.json').write_text(json.dumps(reports,indent=2)+'\n')
    from experiments.analysis.feature60_overview import render_overview
    from experiments.analysis.feature60_outcome_plots import render_outcomes
    body=render_outcomes(reports,out)+(render_overview(reports,out) if not live else '')+body
    if live:body='<section><h1>Live short-context rerun · ours / XGrammar / unconstrained</h1><p>New implementation cohort; incomplete results are provisional. <a href="/feature60-results">Previous completed study</a></p></section>'+body
    if not live:
        body='<p><a href="/feature60-review">Review semantic verdicts · prompts, outputs and token masks</a></p>'+body
    (out/'index.html').write_text(urls(page('Feature60 · comparison results',body).replace('/gepa-results','/feature60-results').replace('GEPA overview','Feature60 overview')).replace('<a href="/feature60-live-results">Previous completed study','<a href="/feature60-results">Previous completed study'))
    return reports


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path,nargs='?',default=ROOT)
    parser.add_argument('--live',action='store_true',help='Separate new-cohort website routes')
    args=parser.parse_args();print(json.dumps([{'model':r['manifest']['model'],'groups':r['groups']} for r in build(args.root,live=args.live)],indent=2))
