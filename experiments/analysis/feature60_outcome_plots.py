"""Outcome stacks and task-level timing; no rescoring or cross-model pooling."""
from collections import Counter
from html import escape
import math

from experiments.analysis.feature60_overview import MODELS

SYSTEMS = [('ours','Ours','#187f71'),('xgrammar_ordered','XGrammar','#506eab'),('unconstrained','Unconstrained','#b37522')]
SCHEMA = [('valid','Schema-valid','#187f71'),('schema_invalid','Schema-invalid','#b84b65'),('invalid_json','Invalid JSON','#ef8b34'),
          ('compiler_rejection','Schema rejected','#a3adb8'),('configuration','Configuration refused','#8c6bb1'),
          ('context_tokens','Context/token exhaustion','#6baed6'),('deadline','Deadline','#d8b365'),('error','Runtime/interruption','#252525'),('pending','Pending','#ededed')]
SEMANTIC = [('pass','Semantic pass','#187f71'),('fail','Semantic fail','#b84b65'),('unknown','Unresolved score','#b7a8d4'),('no_document','No completed document','#a3adb8'),('pending','Pending','#ededed')]


def rows_for(report,system,condition):
    actual='uncached' if system=='unconstrained' else condition
    return [r for r in report['rows'] if r['system']==system and r['condition']==actual]


def outcome(row):
    status=row['status']
    if status=='valid_completion' and row.get('schema') is True:return 'valid'
    if status in {'schema_invalid','invalid_json','compiler_rejection'}:return status
    if status in {'execution_configuration_rejection','execution_configuration_rejected','context_completion_uncertified'}:return 'configuration'
    if status in {'context_exhaustion','answer_exhaustion','token_budget_exhaustion'}:return 'context_tokens'
    if status=='generation_deadline':return 'deadline'
    return 'error'


def counts(report,system,condition,semantic=False):
    selected=rows_for(report,system,condition)
    total=len(report['manifest']['tasks'])*report['manifest']['repetitions']
    result=Counter()
    for r in selected:
        if not semantic:result[outcome(r)]+=1
        elif r.get('semantic') is True:result['pass']+=1
        elif r.get('semantic') is False:result['fail']+=1
        elif r['status'] in {'valid_completion','schema_invalid','invalid_json'}:result['unknown']+=1
        else:result['no_document']+=1
    result['pending']=total-len(selected)
    if result['pending']<0:raise ValueError('Too many observed cells')
    return result


def task_latencies(report,condition):
    data=[]
    for task in report['manifest']['tasks']:
        for system,label,color in SYSTEMS:
            if system not in report['manifest']['systems']:continue
            selected=[r for r in rows_for(report,system,condition) if r['id']==task]
            for r in selected:
                value=r.get('timing',{}).get('output_latency_seconds')
                if value is not None and (isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or value<0):value=None
                data.append(dict(task=task,system=system,label=label,color=color,repetition=r['repetition'],seconds=value,
                                 status=r['status'],valid=r['status']=='valid_completion' and r.get('schema') is True))
    return data


def render_outcomes(reports,out,prefix='/feature60-report'):
    main=[r for r in reports if r.get('phase')=='MAIN']
    if not main:return ''
    lookup={}
    for r in main:
        model=r['manifest']['model']
        if model in lookup:raise ValueError('Multiple MAIN blocks for model; do not silently pool')
        lookup[model]=r
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    body='<section id="outcome-task-plots"><h1>Outcome breakdowns and task-by-task latency</h1><p>Each model is separate. Pending evaluations remain pending; admission refusals are not completions. Unconstrained has one uncached execution, displayed as the same reference in both cache views, never counted as two executions.</p>'
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(out/(name+'.'+ext),dpi=135,bbox_inches='tight')
        plt.close(fig)
        return '<p><a href="'+prefix+'/'+name+'.svg">Download SVG</a></p><img style="width:100%;height:auto" src="'+prefix+'/'+name+'.png" alt="'+escape(name)+'">'
    for condition in ('cold','resident'):
        body+='<h2>'+condition+' artifacts · all scheduled outcomes</h2>'
        for semantic,categories in ((False,SCHEMA),(True,SEMANTIC)):
            title='Semantic outcomes' if semantic else 'Schema conformance and error classification'
            fig,axes=plt.subplots(2,2,figsize=(15,8),layout='constrained')
            for ax,(model,label) in zip(axes.flat,MODELS):
                ax.set_title(label)
                report=lookup.get(model)
                if report is None:ax.text(.5,.5,'No manifest synced yet',transform=ax.transAxes,ha='center');ax.set_axis_off();continue
                sy=[x for x in SYSTEMS if x[0] in report['manifest']['systems']]
                for j,(system,_,_) in enumerate(sy):
                    c=counts(report,system,condition,semantic);left=0
                    for key,_,color in categories:
                        n=c.get(key,0)
                        if n:
                            ax.barh(j,n,left=left,color=color,height=.65)
                            ax.text(left+n/2,j,str(n),ha='center',va='center',fontsize=10,color='white' if key in {'valid','pass','fail','schema_invalid','error'} else '#222')
                        left+=n
                ax.set_yticks(range(len(sy)),[x[1]+(' (same uncached reference)' if x[0]=='unconstrained' else '') for x in sy]);ax.invert_yaxis()
                ax.set_xlim(0,len(report['manifest']['tasks'])*report['manifest']['repetitions']);ax.set_xlabel('Scheduled evaluations')
                ax.spines[['top','right']].set_visible(False)
            fig.suptitle(title+' · '+condition+' · reasoning off',fontsize=17)
            fig.legend(handles=[Patch(facecolor=color,label=label) for _,label,color in categories],loc='outside lower center',ncol=5,frameon=False)
            body+=save(fig,'all-models-'+('semantic-stacked-' if semantic else 'schema-stacked-')+condition)
        body+='<h3>Per-task output latency · '+condition+'</h3><p>Dots: schema-valid completed documents. Crosses: observed latency of an unsuccessful or schema-invalid evaluation, not successful-completion speed. Missing timing produces no point. Validation/scoring excluded. Unconstrained is the same uncached reference in both views. Each row uses the original task order; no latency-based selection.</p>'
        for mi,(model,label) in enumerate(MODELS):
            report=lookup.get(model)
            if report is None:continue
            tasks=report['manifest']['tasks'];data=task_latencies(report,condition)
            fig,ax=plt.subplots(figsize=(14,max(5,len(tasks)*.3)),layout='constrained')
            for si,(system,display,color) in enumerate(SYSTEMS):
                selected=[r for r in data if r['system']==system and r['seconds'] is not None]
                for valid,marker in ((True,'o'),(False,'x')):
                    vals=[r for r in selected if r['valid']==valid]
                    ax.scatter([r['seconds'] for r in vals],[tasks.index(r['task'])+(si-1)*.2 for r in vals],s=22,color=color,marker=marker,
                               label=display+(' (uncached reference)' if system=='unconstrained' else '') if valid else None)
            ax.set_yticks(range(len(tasks)),tasks,fontsize=8);ax.invert_yaxis();ax.set_xlabel('Seconds to observed outcome; crosses are not successful completion');ax.set_xlim(left=0)
            ax.set_title(label+' · '+condition+' · per-task output latency');ax.grid(axis='x',alpha=.25);ax.legend(loc='upper right');ax.spines[['top','right']].set_visible(False)
            name=f'model-{mi}-per-task-latency-{condition}'
            body+='<details><summary>'+label+' · '+str(len(tasks))+' tasks</summary>'+save(fig,name)+'</details>'
    return body+'</section>'
