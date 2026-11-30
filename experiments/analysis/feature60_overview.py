"""Unified all-model views derived solely from the saved feature60 summary."""
from html import escape
from statistics import mean

MODELS = [('Qwen/Qwen3-8B','Qwen3-8B'),('Qwen/Qwen3-14B','Qwen3-14B'),
          ('mistralai/Mistral-7B-Instruct-v0.3','Mistral-7B'),
          ('mistralai/Mistral-Nemo-Instruct-2407','Nemo-12B')]
SYSTEMS = ('ours','xgrammar_ordered')
COLORS = ('#187f71','#506eab')


def main_reports(reports):
    selected=[]
    for model,_ in MODELS:
        matches=[r for r in reports if r.get('phase')=='MAIN' and r['manifest']['model']==model]
        if len(matches)!=1:return []
        selected.append(matches[0])
    return selected


def paired_rows(report,condition):
    lookup={(r['id'],r['repetition'],r['system']):r for r in report['rows'] if r['condition']==condition and r['status']=='valid_completion'}
    pairs=[]
    for (task,rep,system),row in lookup.items():
        other=lookup.get((task,rep,'xgrammar_ordered'))
        if system=='ours' and other is not None:pairs.append((row,other))
    return pairs


def metric(pairs,extract,pooled=False):
    # Match measurement availability too; missing measurements never become zero.
    values=[(extract(a),extract(b)) for a,b in pairs]
    values=[(a,b) for a,b in values if a is not None and b is not None]
    if not values:return [None,None],0
    if pooled:
        result=[100*sum(v[i][0] for v in values)/sum(v[i][1] for v in values) if sum(v[i][1] for v in values) else None for i in (0,1)]
    else:result=[mean(v[i] for v in values) for i in (0,1)]
    return result,len(values)


def memory_delta(row):
    m=row.get('cpu_memory') or {};before=(m.get('before') or {}).get('summed_rss_bytes');peak=m.get('sampled_peak_summed_rss_bytes')
    return None if before is None or peak is None else max(0,peak-before)/2**20


def gpu_delta(row):
    m=row.get('gpu_memory') or {};before=m.get('baseline_allocated_bytes');peak=m.get('peak_allocated_bytes')
    return None if before is None or peak is None else max(0,peak-before)/2**20


def mass(row):
    m=row.get('mask_metrics') or {}
    return (m['removed_mass_sum'],m['steps']) if m.get('steps',0)>0 and m.get('removed_mass_sum') is not None else None


def plot_grid(out,name,title,panels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(14,8.5),layout='constrained')
    for ax,(heading,unit,values,counts) in zip(axes.flat,panels):
        for i,(model,vals) in enumerate(zip(MODELS,values)):
            for j,val in enumerate(vals):
                if val is None:continue
                b=ax.bar(i+(j-.5)*.36,val,.34,color=COLORS[j],label=('Ours','XGrammar')[j] if i==0 else None)
                ax.bar_label(b,labels=[f'{val:.3g}' if 0<abs(val)<10 else f'{val:.1f}'],padding=3,fontsize=9)
        labels=[m[1]+(f'\nn={counts[i]}' if counts else '') for i,m in enumerate(MODELS)]
        ax.set_xticks(range(4),labels);ax.set_title(heading,fontsize=12);ax.set_ylabel(unit)
        ax.spines[['top','right']].set_visible(False);ax.margins(y=.25);ax.set_ylim(bottom=0)
        if all(v==0 for pair in values for v in pair if v is not None):
            ax.set_ylim(0,1);ax.text(.5,.65,'No compilation: prepared artifacts reused',transform=ax.transAxes,ha='center',fontsize=11)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper right',ncol=2,frameon=False)
    fig.suptitle(title,fontsize=17)
    for ext in ('png','svg'):fig.savefig(out/(name+'.'+ext),dpi=150,bbox_inches='tight')
    plt.close(fig)


def render_overview(reports,out):
    reports=main_reports(reports)
    if not reports:return ''
    panels=[]
    for key,title in [('schema_pass','Schema-valid completions'),('semantic_pass','Automatic semantic passes'),('joint_pass','Pass both schema and semantics'),('semantic_unknown','Semantic score unresolved / unavailable')]:
        values=[]
        for r in reports:
            groups=[next(g for g in r['groups'] if g['condition']=='resident' and g['system']==sy) for sy in SYSTEMS]
            values.append([g[key] for g in groups])
        panels.append((title,'Documents out of 60',values,None))
    plot_grid(out,'all-models-reliability','Reliability and semantic accuracy · all four models',panels)
    for condition in ('cold','resident'):
        sets=[paired_rows(r,condition) for r in reports]
        panels=[]
        for key,title in [('output_latency_seconds','End-to-end output latency'),('schema_preparation_seconds','Schema preparation (compile + link where applicable)'),('initialization_seconds','Generator setup'),('generation_seconds','Generation')]:
            data=[metric(p,lambda r:r.get('timing',{}).get(key)) for p in sets]
            panels.append((title,'Mean seconds', [x[0] for x in data],[x[1] for x in data]))
        plot_grid(out,'all-models-performance-'+condition,'Performance · '+condition+' artifacts · matched valid completions',panels)
        panels=[]
        for title,unit,extract,pooled in [
            ('Model-generated tokens','Mean sampled tokens/document',lambda r:(r.get('tokens') or {}).get('sampled_tokens'),False),
            ('Removed probability mass','% of raw probability mass / sampled step',mass,True),
            ('Incremental CPU memory peak','Mean process-tree RSS increase (MiB)',memory_delta,False),
            ('Incremental GPU memory peak','Mean allocated peak above baseline (MiB)',gpu_delta,False)]:
            data=[metric(p,extract,pooled) for p in sets]
            panels.append((title,unit,[x[0] for x in data],[x[1] for x in data]))
        plot_grid(out,'all-models-resources-'+condition,'Tokens, masking and memory · '+condition+' artifacts · matched valid completions',panels)
    def figure(name):
        return f'<p><a href="/feature60-report/{name}.svg">Download SVG</a></p><img style="width:100%;height:auto" src="/feature60-report/{name}.png" alt="{escape(name)}">'
    body='<section id="all-models-overview"><h1>Ours vs. XGrammar · all four models</h1><p>Latest completed 60-task study · reasoning off · one execution per cache setting · no retries. This is the previous implementation, not the pending short-prompt rerun.</p><p><a href="#overview-quality">Reliability / semantics</a> · <a href="#overview-speed">Performance</a> · <a href="#overview-resources">Tokens / masks / memory</a></p>'
    body+='<h2 id="overview-quality">1. Reliability and semantics</h2><p>All 60 scheduled tasks per model and system. Cached outcomes shown; cold correctness counts agree in this study. Semantic passes are automatic scores, independently assessed from schema conformance; unresolved scores and missing documents are not passes.</p>'+figure('all-models-reliability')
    body+='<h3>Failure breakdown · all scheduled tasks (cached)</h3><table><tr><th>Model</th><th>System</th><th>Valid</th><th>Schema-invalid</th><th>Invalid JSON</th><th>Compiler rejection</th><th>Context exhausted</th><th>Deadline</th><th>Other / pending</th></tr>'
    for (_,label),r in zip(MODELS,reports):
        for sy in SYSTEMS:
            g=next(g for g in r['groups'] if g['condition']=='resident' and g['system']==sy);o=g['outcomes']
            keys=['valid_completion','schema_invalid','invalid_json','compiler_rejection','context_exhaustion','generation_deadline']
            vals=[label,'Ours' if sy=='ours' else 'XGrammar']+[o.get(k,0) for k in keys]+[sum(v for k,v in o.items() if k not in keys)+g['pending']]
            body+='<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in vals)+'</tr>'
    body+='</table><h2 id="overview-speed">2. Performance</h2><p>Each model uses only tasks where both methods completed schema-valid. Sample counts appear under every model; cohorts can differ across models. Validation/scoring is excluded. Cold includes schema preparation; cached reuses an in-memory artifact. A latency advantage is not inferred from failed or rejected runs.</p>'
    body+='<p><button onclick="setOverviewCache(\'cold\')">Cold: compile + generate</button> <button onclick="setOverviewCache(\'resident\')">Cached: reuse + generate</button> <strong id="overview-cache-label">Showing cached artifacts</strong></p>'
    for condition in ('cold','resident'):
        body+=f'<div data-overview-cache="{condition}" style="display:{"block" if condition=="resident" else "none"}">'+figure('all-models-performance-'+condition)+'</div>'
    body+='<h2 id="overview-resources">3. Tokens, masking, and memory</h2><p>Same matched-valid rule; each metric additionally requires measurements from both systems. Token counts are model-selected output tokens across all hole answers, excluding input and deterministic insertions. Mask mass is pooled over recorded sampled steps; different prompts/decision positions mean this is diagnostic, not a causal quality comparison.</p><p>Memory charts show incremental request peaks, not isolated compiler/artifact sizes. CPU process-tree RSS is sampled and can double-count shared pages; GPU deltas include KV and generation allocations. Missing measurements are not zeros. Separate disk-load and isolated artifact-memory comparisons are not established by these charts; preparation and memory details remain in the per-task records below.</p>'
    for condition in ('cold','resident'):
        body+=f'<div data-overview-cache="{condition}" style="display:{"block" if condition=="resident" else "none"}">'+figure('all-models-resources-'+condition)+'</div>'
    body+='</section><script>function setOverviewCache(c){document.querySelectorAll("[data-overview-cache]").forEach(e=>e.style.display=e.dataset.overviewCache===c?"block":"none");document.getElementById("overview-cache-label").textContent=c==="cold"?"Showing cold artifacts":"Showing cached artifacts";}</script>'
    return body
