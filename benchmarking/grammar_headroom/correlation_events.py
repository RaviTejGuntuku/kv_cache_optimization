"""Local descriptive container-completion analysis and Matplotlib exports."""
import argparse
import bisect
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmarking.grammar_headroom.correlation_parser import observe


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-dir',type=Path,required=True);args=ap.parse_args()
    root=args.run_dir;analysis=root/'analysis';out=analysis/'figures';out.mkdir(exist_ok=True)
    bundle=json.loads((analysis/'measured.json').read_text());offsets=np.arange(-8,9);events=[];summary=[]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'savefig.dpi':220})
    colors=plt.get_cmap('tab10').colors
    def save(fig,name):
        fig.savefig(out/(name+'.png'),bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    for task in bundle['tasks']:
        run=next(r for r in task['runs'] if r['mode']=='unconstrained');steps=run['steps'];n=len(steps);ends=[len(s['prefix']) for s in steps]
        parsed=observe(steps[-1]['prefix'],task['schema']);selected=[];excluded=0
        for node in parsed['productions']:
            if node['rule'] not in ('object','array') or not node['complete']:continue
            t=bisect.bisect_left(ends,node['end']);opening=bisect.bisect_right(ends,node['start'])
            if t<8 or t+8>=n or opening>t-8:excluded+=1;continue
            close_count=sum(x['role'] in ('}',']') and x['start']>=ends[t-1] and x['end']<=ends[t] for x in parsed['terminals'])
            # Fixed set of old interior keys; present before every pre/post comparison.
            interior=[j for j in range(opening+1,t-3) if ends[j-1]>=node['start']+1 and ends[j]<=node['end']-1]
            control=list(range(max(1,opening-4),opening));key=steps[opening]['position'];pooled=[];layers=[];heads=[];content=[];controls=[]
            for dt in offsets:
                s=steps[t+int(dt)];pooled.append(s['pooled_weights'][key-s['pooled_start']])
                a=np.load(root/run['run_id']/f'{s["step"]:06d}.attention.npy',mmap_mode='r');w=np.asarray(a[:,:,key],dtype=float);layers.append(w.mean(axis=1));heads.append(w)
                content.append(float(np.mean([s['pooled_weights'][steps[j]['position']-s['pooled_start']] for j in interior])) if interior and dt>=-4 else None)
                controls.append(float(np.mean([s['pooled_weights'][steps[j]['position']-s['pooled_start']] for j in control])) if control else None)
            pre=float(np.mean(pooled[4:8]));post=float(np.mean(pooled[9:13]));h=np.array(heads);l=np.array(layers)
            ev={'task':task['task_id'],'production_id':node['id'],'rule':node['rule'],'opening_step':opening,'completion_step':t,'closing_token':steps[t]['token'],'closers_in_token':close_count,'depth_drop':steps[t-1]['parser']['depth']-steps[t]['parser']['depth'],'opener_age':t-opening,'opening_token':steps[opening]['token'],'attention':pooled,'pre':pre,'at_close':pooled[8],'post':post,'close_fold':pooled[8]/pre if pre else None,'post_fold':post/pre if pre else None,'interior_key_count':len(interior),'interior_attention':content,'older_control_attention':controls,'entropy':[steps[t+int(dt)]['probabilities']['entropy'] for dt in offsets],'layer_curve':(l/l[4:8].mean(axis=0).clip(1e-30)).T.tolist(),'head_close_log2_fold':np.log2(h[8].clip(1e-30)/h[4:8].mean(axis=0).clip(1e-30)).tolist()}
            selected.append(ev);events.append(ev)
        item={'task':task['task_id'],'events':len(selected),'unique_completion_steps':len(set(e['completion_step'] for e in selected)),'excluded_for_window_or_young_opener':excluded,'single_closer_events':sum(e['closers_in_token']==1 for e in selected)}
        for name,subset in [('all',selected),('single_closer',[e for e in selected if e['closers_in_token']==1])]:
            if subset:
                z={'n':len(subset),'median_close_fold':float(np.median([e['close_fold'] for e in subset])),'median_post_fold':float(np.median([e['post_fold'] for e in subset])),'fraction_close_increase':float(np.mean([e['close_fold']>1 for e in subset])),'fraction_post_increase':float(np.mean([e['post_fold']>1 for e in subset]))}
                for field in ['interior_attention','older_control_attention']:
                    eligible=[e for e in subset if e[field][4] is not None];ratios=[np.mean(e[field][9:13])/max(1e-30,np.mean(e[field][4:8])) for e in eligible];z[field+'_post_fold']=float(np.median(ratios)) if ratios else None
                item[name]=z
        summary.append(item);print(json.dumps(item),flush=True)
        # Export the existing viewer panels for BOTH modes at its default layer/head.
        for r in task['runs']:
            ss=r['steps'];a=json.loads(gzip.decompress((analysis/'heads'/f'{r["run_id"]}-l0-h0.json.gz').read_bytes()));x=np.arange(len(ss));fig,axs=plt.subplots(2,4,figsize=(18,8));axs=axs.ravel()
            def scatter(ax,xx,yy,title,xlabel,ylabel):
                pairs=[(i,j) for i,j in zip(xx,yy) if isinstance(i,(int,float)) and isinstance(j,(int,float))]
                if pairs:ax.scatter(*np.array(pairs).T,s=11,alpha=.6)
                else:ax.text(.5,.5,'No eligible measurements',transform=ax.transAxes,ha='center')
                ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
            for key,c,label in [('live_mass',colors[0],'Live'),('completed_mass',colors[1],'Completed')]:
                axs[0].plot(x,[v[key] for v in a],label=label,color=c,lw=1)
                count='live_count' if key=='live_mass' else 'completed_count';axs[1].plot(x,[v[key]/v[count] if v[count] and v[key] is not None else np.nan for v in a],label=label,color=c,lw=1)
            axs[0].set(title='Structural attention mass',xlabel='Generation step',ylabel='Attention mass');axs[0].legend();axs[1].set(title='Mean attention per eligible key',xlabel='Generation step',ylabel='Attention / key')
            scatter(axs[2],[s['parser']['depth'] for s in ss],[v['mean_distance'] for v in a],'Depth vs attention distance','Depth','Mean key distance')
            scatter(axs[3],[s['parser']['depth'] for s in ss],[s['probabilities']['entropy'] for s in ss],'Depth vs next-token uncertainty','Depth','Entropy (nats)')
            scatter(axs[4],[s['schema_state'].get('required_remaining') for s in ss],[s['probabilities'].get('closure_mass') for s in ss],'Required fields vs restricted closure','Required remaining','Single-delimiter probability')
            scatter(axs[5],[s['schema_state'].get('branch_candidates') for s in ss],[s['probabilities']['entropy'] for s in ss],'Branch count vs next-token uncertainty','Conservative candidate count','Entropy (nats)')
            scatter(axs[6],x.tolist(),[s['probabilities'].get('excluded_mass') for s in ss],'XGrammar-excluded raw probability','Generation step','Excluded probability')
            if selected:
                ev=selected[0];j=steps[ev['opening_step']]['position'];axs[7].plot(x,[s['pooled_weights'][j-s['pooled_start']] if 0<=j-s['pooled_start']<len(s['pooled_weights']) else np.nan for s in ss]);axs[7].axvline(ev['completion_step'],color='black',ls='--');axs[7].set(title='First eligible matching opener (pooled)',xlabel='Generation step',ylabel='Attention to opener')
            fig.suptitle(f'{task["task_id"]} — {r["mode"]}\nAttention panels: layer 0 / head 0, except explicitly pooled opener panel. No independent-step inference.');fig.tight_layout(rect=(0,0,1,.92));save(fig,f'viewer_{r["run_id"]}_{task["task_id"]}')
    # Event curves: one point per container, not independent replicas; IQR is not a CI.
    fig,axs=plt.subplots(2,3,figsize=(15,9));axs=axs.ravel()
    for ax,task in zip(axs,bundle['tasks']):
        ee=[e for e in events if e['task']==task['task_id']];v=np.array([np.array(e['attention'])/e['pre'] for e in ee]);q=np.quantile(v,[.25,.5,.75],axis=0)
        ax.fill_between(offsets,q[0],q[2],alpha=.2);ax.plot(offsets,q[1],marker='o',ms=3,label='Median; shaded event IQR');ax.axhline(1,c='gray',ls=':');ax.axvline(0,c='black',ls='--');ax.set(title=f'{task["task_id"]} ({len(ee)} events)',xlabel='Steps relative to consumed closing token',ylabel='Matching-opener attention / pre-event mean');ax.legend(fontsize=8)
    axs[-1].axis('off');axs[-1].text(0,.9,'t = -1: query predicting the closing token\nt = 0: closing token consumed; predicts next token\nBaseline: mean of t = -4…-1\nPost: mean of t = +1…+4\nOnly events with complete ±8-step windows.\nMulti-closer tokens can yield multiple events.\nShading is event spread, not confidence.',va='top',linespacing=1.7)
    fig.suptitle('Attention around object/array completion — all layers and heads pooled');fig.tight_layout(rect=(0,0,1,.95));save(fig,'events_matching_opener')
    fig,axs=plt.subplots(1,3,figsize=(16,5))
    for i,task in enumerate(bundle['tasks']):
        ee=[e for e in events if e['task']==task['task_id']];c=colors[i]
        axs[0].scatter([e['pre'] for e in ee],[e['at_close'] for e in ee],color=c,label=task['task_id'],alpha=.65,s=25)
        axs[1].scatter([e['pre'] for e in ee],[e['post'] for e in ee],color=c,alpha=.65,s=25)
        axs[2].scatter([e['opener_age'] for e in ee],[e['post_fold'] for e in ee],color=c,alpha=.65,s=25)
    for ax,title in zip(axs[:2],['At closing-token query','After completion (+1…+4)']):
        ax.set(xscale='log',yscale='log',xlabel='Pre-event opener attention (-4…-1)',ylabel='Opener attention',title=title);lo=min(e['pre'] for e in events)/2;hi=max(max(e['pre'],e['at_close'],e['post']) for e in events)*2;ax.plot([lo,hi],[lo,hi],c='gray',ls=':')
    axs[0].legend(fontsize=8);axs[2].axhline(1,c='gray',ls=':');axs[2].set(xlabel='Age of opening token at completion',ylabel='Post / pre opener attention',yscale='log',title='Does event response depend on opener age?');fig.tight_layout();save(fig,'events_scatterplots')
    fig,axs=plt.subplots(1,5,figsize=(19,6),sharey=True)
    for ax,task in zip(axs,bundle['tasks']):
        v=np.array([e['layer_curve'] for e in events if e['task']==task['task_id']]);im=ax.imshow(np.log2(np.median(v,axis=0).clip(1e-30)),origin='lower',aspect='auto',extent=(-8.5,8.5,-.5,35.5),cmap='RdBu_r',vmin=-2,vmax=2);ax.axvline(0,c='black',ls='--',lw=.7);ax.set(title=task['task_id'],xlabel='Relative step')
    axs[0].set_ylabel('Layer (heads averaged within layer)');fig.colorbar(im,ax=axs.tolist(),label='log₂ attention / pre-event mean; ±2 = 4×',shrink=.8);fig.suptitle('Completion response across every layer (median across events; color clipped at ±2)');save(fig,'events_layer_heatmaps')
    fig,axs=plt.subplots(1,5,figsize=(19,6),sharey=True)
    for ax,task in zip(axs,bundle['tasks']):
        v=np.array([e['head_close_log2_fold'] for e in events if e['task']==task['task_id']]);im=ax.imshow(np.median(v,axis=0),origin='lower',aspect='auto',cmap='RdBu_r',vmin=-2,vmax=2);ax.set(title=task['task_id'],xlabel='Query head')
    axs[0].set_ylabel('Layer');fig.colorbar(im,ax=axs.tolist(),label='Median log₂ closing-query / pre-event attention',shrink=.8);fig.suptitle('Matching-opener attention at completion: all 36 × 32 heads');save(fig,'events_head_heatmaps')
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for i,task in enumerate(bundle['tasks']):
        ee=[e for e in events if e['task']==task['task_id']];v=np.array([e['entropy'] for e in ee]);axs[0].plot(offsets,v.mean(axis=0),label=task['task_id'],color=colors[i]);eligible=[e for e in ee if e['interior_key_count']];ratios=[np.mean(e['interior_attention'][9:13])/max(1e-30,np.mean(e['interior_attention'][4:8])) for e in eligible];axs[1].scatter(np.full(len(ratios),i),ratios,color=colors[i],alpha=.65)
    axs[0].axvline(0,c='black',ls='--');axs[0].set(xlabel='Relative step',ylabel='Mean next-token entropy (nats)',title='Next-token uncertainty around completion');axs[0].legend(fontsize=8);axs[1].axhline(1,c='gray',ls=':');axs[1].set(xticks=range(5),xticklabels=[t['task_id'] for t in bundle['tasks']],ylabel='Post / pre mean attention per old interior key',yscale='log',title='Attention to fixed, previously generated interior keys');axs[1].tick_params(axis='x',rotation=30);fig.tight_layout();save(fig,'events_entropy_and_interior')
    result={'definition':'t=0 is query consuming closing-token shard; t=-1 predicts it. Pre=-4..-1; post=+1..+4; full ±8 windows and opener present throughout required. Unconstrained only. Object/array completion only. Mixed delimiter shards retained and flagged; shared-step events are dependent. Pooled all layers/heads unless labeled. Old interior keys are fixed before t=-4 and include descendants, not only direct production members. No causal or significance claims.','tasks':summary,'events':events}
    (analysis/'completion_events.json').write_text(json.dumps(result));print('DONE',len(events),'events;',len(list(out.glob('*.png'))),'PNG figures',flush=True)

if __name__=='__main__':main()
