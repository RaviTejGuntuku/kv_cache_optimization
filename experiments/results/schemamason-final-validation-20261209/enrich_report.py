import json,csv,statistics
from pathlib import Path
base=Path('experiments/results/schemamason-final-validation-20261209')
a=base/'analysis'; raw=base/'raw/ubm0odyd1o6z88/__remote_paths/workspace/schemamason-final/results'
s=json.loads((a/'summary.json').read_text());s['gpu']='A40';s['full_rerun_blockers']=['Admission v4 covers 18/60 Nemo tasks and 0/60 on the other three model profiles; refusals are not successes.']
if not s['full_run_performance_gate']:s['full_rerun_blockers'].append('The preregistered stability/performance gate did not pass; see unstable_after_ten.')
s['task_balanced_means']={reg:{arm:statistics.mean(x['mean'] for x in s['statistics'] if x['regime']==reg and x['arm']==arm) for arm in ['control','optimized']} for reg in ['compile_included','precompiled']}
(a/'summary.json').write_text(json.dumps(s,indent=2)+'\n')
rows=[]
for p in sorted((raw/'measured').glob('rep-*/*/evaluations/*.json')):
 r=json.loads(p.read_text()); q={k:r[k] for k in ['task','regime','arm','repetition','end_to_end_seconds']}
 for section in ['timing','components']:
  for k,v in r.get(section,{}).items():
   if k.endswith('_seconds') and isinstance(v,(float,int)):q[section+'.'+k]=v
 q['semantic_mask_setup_seconds']=r.get('generation',{}).get('semantic_mask_setup_seconds')
 for k,v in r.get('preparation',{}).get('detail',{}).items():
  if k.endswith('_seconds') and isinstance(v,(float,int)):q['request_preparation.'+k]=v if r['regime']=='compile_included' else 0
 rows.append(q)
with (a/'component-observations.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))));w.writeheader();w.writerows(rows)
with (a/'REPORT.md').open('a') as f:
 f.write('\n## Interpretation and scope\n\nHardware: one Secure A40 at $0.59/hour; pinned Mistral Nemo. Control aedd5f73c versus optimized 5a16c13b9. Both use admission v3 and identical native code. Two runtime changes reuse prepared admission envelopes/hash prefixes and immutable vocabulary serialization. No prompt, token choice, mask or scoring change.\n\nAll 80 matched pairs have exactly equal outputs, prompt/output token IDs, mask diagnostics and semantic scores. The semantic_score fields are explicitly not_scored in this timing runner; their equality is not a rubric evaluation. Exact output equality establishes unchanged semantic behavior on this subset, not universal semantic accuracy. All 160 raw observations are retained and SHA256-verified locally.\n\nFive repeats per task/arm/regime, extended to ten for the two tasks whose compilation-inclusive CV exceeded 10%. Unequal repetition counts make pooled means overweight those two tasks; the following means give each task equal weight.\n\n| Regime | Control mean (s) | Optimized mean (s) | Reduction |\n|---|---:|---:|---:|\n')
 for reg,d in s['task_balanced_means'].items():f.write(f"| {reg} | {d['control']:.4f} | {d['optimized']:.4f} | {1-d['optimized']/d['control']:.1%} |\n")
 f.write('\nTasks still above 10% CV after ten: '+str(s['unstable_after_ten'])+'. The primary bootstrap resamples only six tasks and is conditional on this selected subset. It is not a full-workload confidence interval.\n\nCompilation-inclusive cost includes new vocabulary/context preparation. Precompiled runtime is the user-prioritized endpoint. Component timers in component-observations.csv overlap; they must not be added as disjoint percentages. Per-task mean, median and variability are above and in the figure.\n\nFull 960-cell rerun remains blocked by conservative admission coverage. Original results and adjudications are unchanged. Separate admission-v4 GPU results are reported independently.\n')
print(json.dumps({k:s[k] for k in ['records','task_balanced_means','median_per_task_precompiled_speedup','paired_task_bootstrap_95_interval','unstable_after_ten','full_run_performance_gate']},indent=2))
