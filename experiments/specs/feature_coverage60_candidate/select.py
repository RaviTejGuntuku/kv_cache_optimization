"""Freeze a feature-focused development suite; not a representative random sample."""
import collections,copy,hashlib,json
from pathlib import Path
from experiments.specs.feature_extraction60_candidate.build import digest
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
raw=json.loads((HERE/'source_pool.json').read_text());pool={t['id']:t for t in raw['tasks']}
xg={r['id']:r for r in json.loads((HERE/'pool_xgrammar.json').read_text())['results']}
ours={r['id']:r for r in json.loads((HERE/'pool_ours.json').read_text())['results']}
probes={r['id']:r for r in json.loads((HERE/'enforcement_probes.json').read_text())['results']}
reviewed=json.loads((ROOT/'experiments/specs/feature_extraction60_candidate/tasks.json').read_text())['tasks']
rubrics={r['id']:r for r in json.loads((ROOT/'experiments/specs/feature_extraction60_candidate/reviewed_rubrics.json').read_text())['rubrics']}
old=json.loads((ROOT/'experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks'];old_by_hash={digest(t['schema']):t for t in old}
excluded={r['id'] for r in json.loads((HERE/'preflight_exclusions.json').read_text())['excluded']}
chosen=[];reasons={}
for id in sorted(pool):
 if id in excluded or ours.get(id,{}).get('status')!='compiled':continue
 if xg[id]['status']=='rejected':chosen.append(pool[id]);reasons[id]='Verified XGrammar integer-bound conversion rejection; our compiler accepts unchanged schema.'
 elif probes.get(id,{}).get('admitted_invalid'):chosen.append(pool[id]);reasons[id]='Verified independently invalid reference mutation admitted through EOS by XGrammar; our compiler accepts unchanged schema.'
seen={f for t in chosen for f in t['active_feature_tags']};families=collections.Counter(t['upstream_record'].get('source',t['suite']) for t in chosen)
while len(chosen)<60:
 candidates=[t for t in pool.values() if t['id'] not in excluded and t['id'] not in {x['id'] for x in chosen} and t['schema_sha256'] not in {x['schema_sha256'] for x in chosen} and ours.get(t['id'],{}).get('status')=='compiled']
 if not candidates:raise RuntimeError('Not enough verified distinct source schemas')
 def rank(t):
  family=t['upstream_record'].get('source',t['suite']);tags=set(t['active_feature_tags'])-{'type','required'}
  return (-len(tags-seen),t['id'] not in rubrics and t['schema_sha256'] not in old_by_hash,families[family],-len(tags),t['id'])
 t=sorted(candidates,key=rank)[0];chosen.append(pool[t['id']]);reasons[t['id']]='Source-reviewed feature-diversity control; maximize new activated feature tags, then source-family diversity, breadth and stable ID.'
 seen.update(t['active_feature_tags']);families[t['upstream_record'].get('source',t['suite'])]+=1
assert len({t['schema_sha256'] for t in chosen})==60
for t in chosen:
 t['selection_reason']=reasons[t['id']];t['compiler']=ours[t['id']];t['xgrammar']=xg[t['id']]
 t['contrast']='xgrammar_rejection' if xg[t['id']]['status']=='rejected' else 'xgrammar_admits_invalid' if probes.get(t['id'],{}).get('admitted_invalid') else 'shared_coverage_control'
 t['enforcement_probe']=probes.get(t['id'])
 historical=old_by_hash.get(t['schema_sha256']);t['historical_task_id']=historical['id'] if historical else None
 t['benchmark']='mdonigian' if t['suite']=='mdonigian' else 'Benchson'
 t['input']=dict(kind='extraction' if t['suite']=='mdonigian' else 'create_by_description',prompt_or_description=t['input_text'])
 t['target_outcome']='schema_valid_and_source_faithful'
 t['semantic_rubric_status']='source_reviewed_specification_executable_adapter_pending' if t['id'] in rubrics else 'existing_original60_rubric_reusable_after_identity_check' if historical else 'source_review_required_before_GPU'
 if t['id'] in rubrics:t['source_reviewed_rubric']=rubrics[t['id']]
 t['provenance']['license']='Apache-2.0' if t['suite']=='mdonigian' else 'MIT'
 if historical:
  assert t['input']==historical['input'] and t['reference']==historical['reference'], 'Historical rubric identity mismatch'
 additions={r['id']:r for r in json.loads((HERE/'source_review_additions.json').read_text())['reviews']}
 if t['id'] in additions:
  t['source_review_addition']=additions[t['id']]
  t['semantic_rubric_status']='new_source_reviewed_specification_executable_adapter_pending'
 t['exposure']='Development-exposed source selection; includes original60 tasks and Benchson train. Not held-out.'
summary=dict(tasks=len(chosen),sources=dict(collections.Counter(t['suite'] for t in chosen)),contrasts=dict(collections.Counter(t['contrast'] for t in chosen)),activated_feature_task_counts=dict(sorted(collections.Counter(f for t in chosen for f in t['active_feature_tags']).items())),semantic_readiness=dict(collections.Counter(t['semantic_rubric_status'] for t in chosen)))
preflight_path=HERE/'runtime_preflight.json'
preflight=json.loads(preflight_path.read_text()) if preflight_path.exists() else {'results':[]}
preflight_rows={r['id']:r for r in preflight['results']}
verified=all(preflight_rows.get(t['id'],{}).get('preparation')=='prepared' and preflight_rows[t['id']]['schema_sha256']==t['schema_sha256'] for t in chosen)
status='FROZEN_SELECTION_CPU_VERIFIED_SEMANTIC_SCORER_ADAPTER_PENDING' if verified else 'FROZEN_SELECTION_CPU_PREFLIGHT_PENDING'
result=dict(version='feature-coverage60-candidate-v1',status=status,selection='Targeted feature-coverage stress suite: include all verified positive contrast tasks available in the audited pool; fill with feature-diverse, source-reviewed shared-coverage controls. No model outputs/latencies used.',coverage_interpretation='Compilation rejection and accepted-but-unenforced are separate. Admitted-invalid diagnostics are CPU language-membership tests, not generated model failures.',pool_inventory=dict(qualifying=len(pool),xgrammar_accepted=sum(r['status']=='accepted' for r in xg.values()),xgrammar_rejected=sum(r['status']=='rejected' for r in xg.values()),policy='Unversioned or explicit2020-12; no schema rewriting/legacy adapters'),missing_families=['dependentRequired','contains/minContains/maxContains','propertyNames','prefixItems','unevaluatedProperties/unevaluatedItems','activated_recursive_static_refs'],summary=summary,tasks=chosen)
(HERE/'tasks.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
(HERE/'selection_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
