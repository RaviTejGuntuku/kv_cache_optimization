"""Paired task-level estimates for the small, exploratory schema cohort."""
import csv
import json
import random

SCORABLE={'pass','syntactic_failure','wrong_result','output_contract_failure'}


def paired_estimate(pairs):
    if not pairs:return {'n':0,'delta':None,'interval_95':None}
    values=[int(b=='pass')-int(a=='pass') for a,b in pairs];rng=random.Random(0)
    boot=sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(2000))
    return {'n':len(values),'delta':sum(values)/len(values),'interval_95':[boot[49],boot[1949]],
            'pass_to_fail':sum(a=='pass' and b!='pass' for a,b in pairs),'fail_to_pass':sum(a!='pass' and b=='pass' for a,b in pairs)}


def metrics(tasks):
    models=sorted({t['model'] for t in tasks});rows=[]
    def compare(label,left,right):
        ids=sorted(set(left)&set(right))
        pairs=[(left[i]['outcome'],right[i]['outcome']) for i in ids if left[i]['outcome'] in SCORABLE and right[i]['outcome'] in SCORABLE]
        rows.append({'comparison':label,**paired_estimate(pairs)})
    groups={}
    for model in models:
        subset=[t for t in tasks if t['model']==model]
        for policy,budget in [('full_kv',None),('fifo',512),('h2o',512),('fifo',2048),('h2o',2048)]:
            groups[model,policy,budget]={t['source_task_id']:r for t in subset for r in t['runs'] if r['policy']==policy and r['parameters'].get('decode_budget')==budget}
        for budget in [512,2048]:
            for policy in ['fifo','h2o']:compare(f'{model}: {policy} P+{budget} minus FULL',groups[model,'full_kv',None],groups[model,policy,budget])
            compare(f'{model}: H2O minus FIFO at P+{budget}',groups[model,'fifo',budget],groups[model,'h2o',budget])
    for i,model in enumerate(models):
        for other in models[i+1:]:compare(f'FULL: {other} minus {model}',groups[model,'full_kv',None],groups[other,'full_kv',None])
    return {'unit':'task; success-rate differences','warning':'Exploratory paired percentile bootstrap; tiny cohorts give coarse intervals. No population-generalization claim.','comparisons':rows}


def write_metrics(tasks,dest):
    (dest/'paired-metrics.json').write_text(json.dumps(metrics(tasks),indent=2))
    with (dest/'cases.csv').open('w') as f:
        fields=['task_id','model','benchmark','adapted','policy','decode_budget','capacity','outcome','finish_reason','elapsed_seconds','reused_from','decode_removed_entries']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for t in tasks:
            for r in t['runs']:
                writer.writerow({'task_id':t['source_task_id'],'model':t['model'],'benchmark':t['benchmark'],'adapted':bool(t.get('adaptation')),
                                 **{k:r.get(k) for k in ['policy','capacity','outcome','finish_reason','elapsed_seconds','reused_from']},
                                 'decode_budget':r['parameters'].get('decode_budget'),'decode_removed_entries':r.get('scores',{}).get('decode_removed_entries')})
