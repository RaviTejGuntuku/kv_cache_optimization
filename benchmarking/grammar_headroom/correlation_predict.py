"""Exploratory leave-schema-family-out future-attention prediction on local raw data."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-dir',type=Path,required=True);ap.add_argument('--analysis',type=Path,required=True);args=ap.parse_args()
    bundle=json.loads((args.analysis/'measured.json').read_text());cohort=json.loads((args.run_dir/'manifest.json').read_text())['cohort'];families={t['task_id']:t['family'] for t in cohort['tasks']};datasets=[]
    horizon=16
    for task in bundle['tasks']:
        for run in task['runs']:
            if run['mode']!='unconstrained':continue
            st=run['steps'];n=len(st);prod={p['id']:p for p in run['productions']};rows=[]
            for s in st:
                a=np.load(args.run_dir/run['run_id']/f'{s["step"]:06d}.attention.npy',mmap_mode='r')
                # One prespecified pooled signal; no head selection or significance fishing.
                rows.append(np.asarray(a.mean(axis=(0,1)),dtype=np.float64))
            X=[];Y=[];cum=np.zeros(len(rows[-1]));past=[]
            for t in range(n-horizon):
                s=st[t];w=rows[t]
                if t:
                    old=rows[t-1];cum[:len(old)]+=old;past.append(old)
                if s['parse_status']=='dead':continue
                for tok in st[1:t+1]:
                    ann=tok['token_annotations'];pid=ann.get('production_id');depths=ann.get('depths',[])
                    if not pid or len(depths)!=1:continue
                    j=tok['position'];age=t-tok['step'];future=[r[j] for r in rows[t+1:t+1+horizon]]
                    prior=[r[j] for r in past[-16:] if j<len(r)]
                    role=ann.get('roles',[]);complete=prod.get(pid,{}).get('completed_step')
                    features=[w[j],cum[j]/max(1,age),np.mean(prior) if prior else 0,age,len(w),
                              float(complete is not None and complete<=s['step']),depths[0],s['parser']['depth'],
                              float('key' in role),float('number' in role),float('string_value' in role),float(any(x in role for x in ['{','}','[',']']))]
                    X.append(features);Y.append(np.mean(future))
            if X:datasets.append({'task':task['task_id'],'family':families[task['task_id']],'X':np.array(X),'y':np.array(Y)})
    results=[]
    for test in datasets:
        train=[d for d in datasets if d['family']!=test['family']]
        if not train:continue
        scores=[]
        for columns in [5,12]:
            x=np.concatenate([d['X'][:,:columns] for d in train]);y=np.concatenate([d['y'] for d in train]);mean=x.mean(0);scale=x.std(0);scale[scale<1e-12]=1
            z=(x-mean)/scale;z=np.column_stack([np.ones(len(z)),z]);reg=np.eye(z.shape[1])*1.;reg[0,0]=0
            beta=np.linalg.solve(z.T@z+reg,z.T@y);target=np.column_stack([np.ones(len(test['y'])),(test['X'][:,:columns]-mean)/scale]);prediction=target@beta
            scores.append(float(np.mean((prediction-test['y'])**2)))
        results.append({'task_id':test['task'],'held_out_family':test['family'],'observations':len(test['y']),'baseline_mse':scores[0],'parser_mse':scores[1],'relative_mse_reduction':1-scores[1]/scores[0] if scores[0] else None})
    report={'status':'exploratory, not a significance test','horizon':horizon,'pooling':'mean attention across every layer and query head; generated key positions only',
            'split':'leave schema family out; short and long connections always held out together','predictor':'standardized ridge regression, lambda=1; no hyperparameter tuning',
            'baseline':'current weight, historical mean weight, recent mean weight, distance, context length','augmented':'baseline plus local completion, token/current depth, and four role indicators',
            'limitations':'Five conditions/four families; correlated observations; no confidence or equivalence claim. Pooled negative result does not exclude head-specific signal.', 'tasks':results}
    (args.analysis/'prediction.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
