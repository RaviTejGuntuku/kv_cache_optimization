"""Compare paired outputs and equal-prefix raw measurements after local verification."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--analysis',type=Path,required=True);a=p.parse_args()
    bundle=json.loads((a.analysis/'measured.json').read_text());inventory={x['path']:x['sha256'] for x in json.loads((a.run_dir/'inventory.json').read_text())};results=[]
    for task in bundle['tasks']:
        modes={r['mode']:r for r in task['runs']}
        if not all(m in modes for m in ['unconstrained','constrained']):continue
        u,c=[modes[m] for m in ['unconstrained','constrained']]
        ur,cr=[json.loads((a.run_dir/r['run_id']/'run.json').read_text()) for r in [u,c]]
        shared=0
        for x,y in zip(ur['output_ids'],cr['output_ids']):
            if x!=y:break
            shared+=1
        # Step zero is the shared prompt; step k consumes k generated tokens.
        comparable=min(shared+1,len(u['steps']),len(c['steps']));identical={}
        for kind in ['attention','logits']:
            identical[kind]=sum(inventory[f'{u["run_id"]}/{i:06d}.{kind}.npy']==inventory[f'{c["run_id"]}/{i:06d}.{kind}.npy'] for i in range(comparable))
        results.append({'task_id':task['task_id'],'unconstrained_outcome':u['outcome'],'constrained_outcome':c['outcome'],
                        'unconstrained_tokens':len(ur['output_ids']),'constrained_tokens':len(cr['output_ids']),
                        'unconstrained_seconds':ur.get('elapsed_seconds'),'constrained_seconds':cr.get('elapsed_seconds'),
                        'identical_output_ids':ur['output_ids']==cr['output_ids'],'shared_output_prefix_tokens':shared,'comparable_prefix_steps':comparable,
                        'byte_identical_attention_steps':identical['attention'],'byte_identical_logit_steps':identical['logits'],
                        'mean_excluded_probability':sum(s['probabilities'].get('excluded_mass',0) for s in c['steps'])/len(c['steps']),
                        'raw_top_excluded_steps':sum(s['probabilities'].get('raw_top_excluded',False) for s in c['steps'])})
    report={'interpretation':'The mask is applied after the model forward pass. Identical prefixes should have identical attention and raw logits. Different-prefix comparisons are descriptive, not direct effects of the mask on attention. One greedy sample per condition.','tasks':results}
    (a.analysis/'comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
