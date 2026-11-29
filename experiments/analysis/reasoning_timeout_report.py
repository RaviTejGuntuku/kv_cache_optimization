"""Separate report of longer-window replays; preserve frozen original outcomes."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

THRESHOLDS=(120,300,600,1200)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_thresholds(rows):
    result=[]
    for seconds in THRESHOLDS:
        counts=Counter()
        for row in rows:
            obs=next((o for o in row['threshold_observations'] if o['seconds']==seconds),None)
            if not obs or not obs['observed']:
                counts['unobserved']+=1
            elif obs['valid_completion_by_threshold']:
                counts['valid_completion']+=1
            else:
                counts[obs['outcome']]+=1
        result.append(dict(seconds=seconds,counts=dict(counts),selected=len(rows),
                           observed=len(rows)-counts['unobserved']))
    return result


def detail_record(attempt):
    if attempt is None: return None
    result={k:v for k,v in attempt.items() if k not in ('calls','generation')}
    result['calls']=[]
    for call in attempt.get('calls',[]):
        c={k:v for k,v in call.items() if k not in ('input_ids','output_ids','conversation_messages')}
        c['input_token_count']=len(call.get('input_ids',[]))
        c['output_token_count']=len(call.get('output_ids',[]))
        result['calls'].append(c)
    generation=attempt.get('generation',{})
    result['mask_metrics']=generation.get('mask_metrics')
    return result


def figures(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    assets=[]
    fig,ax=plt.subplots(figsize=(9,4))
    thresholds=summary['thresholds'];bottom=[0]*len(thresholds)
    for outcome,color in [('valid_completion','#248266'),('terminal_failure','#cc645d'),('still_running','#5180b4'),('unobserved','#dddddd')]:
        values=[t['counts'].get(outcome,0) for t in thresholds]
        ax.bar([str(t['seconds']//60) for t in thresholds],values,bottom=bottom,label=outcome,color=color)
        bottom=[x+y for x,y in zip(bottom,values)]
    ax.set(xlabel='Generation elapsed time (minutes)',ylabel='Selected evaluations',title='Extended replay: observed outcomes at fixed time thresholds')
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(output/f'threshold-completion.{ext}',dpi=170)
    plt.close(fig)
    assets.append(dict(name='threshold-completion',caption='Uses saved threshold observations only. Unobserved includes pending runs and horizons beyond operational censoring. Still running does not mean failure or nontermination.'))
    fig,ax=plt.subplots(figsize=(11,max(4,len(summary['rows'])*.48)))
    for i,r in enumerate(summary['rows']):
        ax.scatter(r['original_cap_seconds']/60,i,marker='|',s=150,color='black',label='Original cutoff' if i==0 else None)
        if r['extended_generation_seconds'] is not None:
            color='#248266' if r['status']=='valid_completion' else '#d48b37' if r['status']=='operational_censor' else '#cc645d'
            ax.scatter(r['extended_generation_seconds']/60,i,marker='>' if r['status']=='operational_censor' else 'o',color=color)
        ax.annotate(r['status'],(0,i),xytext=(5,5),textcoords='offset points',fontsize=7)
    ax.set_yticks(range(len(summary['rows'])),[r['cell_id'] for r in summary['rows']],fontsize=7)
    ax.set(xlabel='Generation time (minutes)',title='Original cutoff versus extended observed duration')
    ax.legend(fontsize=8);fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(output/f'attempt-durations.{ext}',dpi=170)
    plt.close(fig)
    assets.append(dict(name='attempt-durations',caption='Black ticks: original generation cutoffs. Green dots: valid completion. Orange right arrows: operational censoring, not completion. Red dots: other terminal outcomes. Pending runs have no invented duration.'))
    return assets


def generate_report(original_dir,diagnostic_dir,output_dir,*,graphs=True):
    original_dir,diagnostic_dir,output_dir=map(Path,(original_dir,diagnostic_dir,output_dir))
    manifest=read(diagnostic_dir/'manifest.json')
    if sha(original_dir/'manifest.json')!=manifest['original_manifest_sha256']:
        raise ValueError('Original manifest hash mismatch')
    selection=manifest['selection']
    names=[r['cell_id'] for r in selection]
    if len(names)!=len(set(names)):raise ValueError('Duplicate selected identity')
    unexpected={p.stem for p in (diagnostic_dir/'attempts').glob('*.json')}-set(names)
    if unexpected:raise ValueError(f'Unexpected diagnostic attempts: {unexpected}')
    output_dir.mkdir(parents=True,exist_ok=True);(output_dir/'details').mkdir(exist_ok=True)
    rows=[]
    for entry in selection:
        cell=entry['cell_id'];original_path=original_dir/'attempts'/entry['original_attempt_file']
        if sha(original_path)!=entry['original_attempt_sha256']:raise ValueError('Original attempt hash mismatch: '+cell)
        old=read(original_path)
        if old['status']!='generation_deadline' or old['reasoning'] is not True:
            raise ValueError('Selection is not an original reasoning-on deadline: '+cell)
        path=diagnostic_dir/'attempts'/f'{cell}.json'
        new=read(path) if path.exists() else None
        if new and new.get('original_attempt')!=entry:raise ValueError('Diagnostic provenance mismatch: '+cell)
        key=hashlib.sha256(cell.encode()).hexdigest()[:20]
        row=dict(cell_id=cell,task_id=entry['task_id'],system=entry['system'],mask_mode=entry.get('mask_mode'),
                 original_status=old['status'],original_cap_seconds=entry['original_generation_cap_seconds'],
                 original_generation_seconds=old.get('generation_seconds'),
                 original_last_recorded_phase=old.get('calls',[])[-1].get('phase') if old.get('calls') else None,
                 status=new['status'] if new else 'pending',started=(diagnostic_dir/'started'/f'{cell}.json').exists(),
                 extended_generation_seconds=new.get('generation_seconds') if new else None,
                 phase_at_original_timeout=new.get('phase_at_original_timeout') if new else None,
                 threshold_observations=new.get('threshold_observations',[]) if new else [],
                 answer_tokens=new.get('answer_tokens') if new else None,
                 reasoning_tokens=new.get('reasoning_tokens') if new else None,
                 detail=f'details/{key}.json')
        cutoff_path=diagnostic_dir/'user_cutoffs'/f'{cell}.json'
        row['user_cutoff']=read(cutoff_path) if cutoff_path.exists() else None
        rows.append(row)
        detail=dict(summary=row,original=detail_record(old),extended=detail_record(new),
                    original_raw=str(original_path),extended_raw=str(path) if new else None,
                    checkpoint_raw=str(diagnostic_dir/'checkpoints'/f'{cell}.jsonl'))
        (output_dir/'details'/f'{key}.json').write_text(json.dumps(detail,ensure_ascii=False))
    statuses=dict(Counter(r['status'] for r in rows))
    summary=dict(generated_at=datetime.now(timezone.utc).isoformat(),selected=len(rows),
                 finalized=len(rows)-statuses.get('pending',0),statuses=statuses,rows=rows,
                 thresholds=summarize_thresholds(rows),manifest=manifest,
                 limitations=['Separate diagnostic cohort; original 144-evaluation results remain frozen.',
                 'New evaluations start from the original snapshot, not a continuation of the timed-out token stream. No retries.',
                 'Operational censoring is not evidence of nontermination or invalidity.',
                 'Threshold charts use recorded observations; pending and unobserved horizons are not failures.',
                 'One seed; schema validity is distinct from semantic correctness.'])
    summary['figures']=figures(summary,output_dir) if graphs else []
    (output_dir/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('original_dir','diagnostic_dir','output_dir'):parser.add_argument(name,type=Path)
    parser.add_argument('--no-graphs',action='store_true')
    args=parser.parse_args()
    result=generate_report(args.original_dir,args.diagnostic_dir,args.output_dir,graphs=not args.no_graphs)
    print(json.dumps(dict(selected=result['selected'],finalized=result['finalized'],statuses=result['statuses'])))
