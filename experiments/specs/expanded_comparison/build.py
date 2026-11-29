"""Freeze a development suite; no model execution or compiler screening."""
import copy,json,hashlib,collections
from pathlib import Path
from jsonschema import Draft202012Validator
from implementation.task_manifest import load_manifest
from implementation.tests.check_contract_tasks import digest
OUT=Path(__file__).parent
rows=[]; exclusions=[]; seen={}; sources={}
def read(path):
 p=Path(path);sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
def dialects(s):
 if isinstance(s,dict):
  if '$schema' in s:yield s['$schema']
  for k,v in s.items():
   if k in ['properties','patternProperties','$defs','definitions','dependentSchemas'] and isinstance(v,dict):
    for child in v.values():yield from dialects(child)
   elif k in ['items','additionalProperties','contains','propertyNames','if','then','else','not','unevaluatedProperties','unevaluatedItems']:yield from dialects(v)
   elif k in ['allOf','anyOf','oneOf','prefixItems'] and isinstance(v,list):
    for child in v:yield from dialects(child)
def add(task,source,group):
 t=copy.deepcopy(task);id=t['id'];s=t['schema'];alias=dict(source_manifest=source,id=id,benchmark=t.get('benchmark'),upstream_id=t.get('upstream_id'))
 reason=None
 if any(d.rstrip('#')!='https://json-schema.org/draft/2020-12/schema' for d in dialects(s)):reason='explicit_other_dialect_archived_by_MVP_policy'
 try:
  Draft202012Validator.check_schema(s)
  if not Draft202012Validator(s).is_valid(t['reference']):reason=reason or 'reference_not_valid_under_2020_12'
  for p in t['probes']:
   if Draft202012Validator(s).is_valid(p['instance'])!=p['expected_valid']:reason=reason or 'saved_probe_oracle_mismatch'
 except Exception as e:reason=reason or ('oracle_unavailable_or_invalid_schema:'+type(e).__name__)
 if reason:
  exclusions.append(dict(**alias,reason=reason,schema_sha256=digest(s),original_target_outcome=t.get('target_outcome'),task=t));return False
 key=(digest(s),digest(t['input']))
 if key in seen:
  seen[key]['source_aliases'].append(alias);return False
 t.setdefault('schema_origin','original');t.setdefault('task_origin','authored_prompt' if t['schema_origin']=='authored' else 'original');t.setdefault('benchmark','authored_contract_stress')
 t['schema_sha256']=digest(s);t['input_sha256']=digest(t['input'])
 t['expected_compiler_support']=t.get('current_execution',t.get('source_profile',{}))
 t['historical_target_outcome']=t.get('target_outcome');t['target_outcome']='valid_task_completion'
 t['source_aliases']=[alias];t['selection_group']=group;t['selection_reason']=t.get('focus',t.get('name','Frozen source schema and prompt; no compiler-success filtering'))
 rows.append(t);seen[key]=t;return True
anchors='experiments/specs/mvp_first_results_15.json'
for t in read(anchors)['tasks']:assert add(t,anchors,'anchor15')
contract='docs/benchmark_contract_tasks/tasks.json'
for t in read(contract)['tasks']:add(t,contract,'original_semantic_contract')
head='experiments/specs/structured_generation_headroom/suite44/tasks.json'
witness=rows[1]['input']['prompt_or_description']
for t in read(head):
 s=read(t['schema_path']);examples=read(t['examples_path'])
 raw=dict(schema=s,description=witness)
 candidate=dict(id=t['task_id'],benchmark='original_headroom44',upstream_id=t['source_id'],schema=s,schema_origin='original',task_origin='authored_prompt',upstream_record=raw,upstream_record_sha256=digest(raw),upstream_record_kind='frozen_schema_snapshot_not_full_upstream_record',input=dict(prompt_or_description=witness),reference=examples['valid'][0],probes=[dict(label=f'{kind}-{i}',instance=v,expected_valid=kind=='valid') for kind in ['valid','invalid'] for i,v in enumerate(examples[kind])],target_outcome='valid_task_completion',headroom_provenance=t,prompt_note='Exact historical harness witness prompt; authored, not upstream semantic task.')
 assert hashlib.sha256(Path(t['schema_path']).read_bytes()).hexdigest()==t['schema_sha256']
 add(candidate,head,'original_headroom44')
# Preserve existing adversarial constructor and runtime cases as a separate stratum.
for source in ['docs/targeted_contract_stress/tasks.json','docs/collection_uniqueness_smoke/tasks.json','docs/numeric_uniqueness_smoke/tasks.json','docs/v26_corpus_smoke/tasks.json']:
 for t in read(source)['tasks']:add(t,source,'targeted_contract_stress')
# Add original create-by-description tasks, ranked by schema structure, not model outcomes.
path=Path('/tmp/schema-design-audit/benchson.jsonl');sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
candidates=[]
for rawline in path.read_text().splitlines():
 raw=json.loads(rawline);s=raw['schema'];s=json.loads(s) if isinstance(s,str) else s
 if list(dialects(s)):continue
 ref=raw['reference_json'];ref=json.loads(ref) if isinstance(ref,str) else ref
 candidates.append((len(json.dumps(s)),raw,s,ref))
for _,raw,s,ref in sorted(candidates,key=lambda x:(-x[0],x[1]['name'])):
 if len(rows)>=72:break
 t=dict(id='B-'+raw['name'],benchmark='benchson',upstream_id=raw['name'],schema=s,schema_origin='original',task_origin='original',upstream_record=raw,upstream_record_sha256=digest(raw),input=dict(kind='create_by_description',prompt_or_description=raw['description']),reference=ref,probes=[dict(label='unchanged upstream reference',instance=ref,expected_valid=True)],target_outcome='valid_task_completion',reference_origin='upstream',selection_reason='Original create-by-description, selected by descending serialized schema size among default-2020-12 records; no model outcome filter')
 add(t,str(path),'additional_original_semantic')
manifest=dict(version='targeted-contract-stress-v1',scope='Frozen development suite, deliberately enriched for difficult and previously observed cases; NOT heldout or a representative corpus estimate.',selection=dict(dedup='Exact schema plus input object canonical SHA256; aliases retained',dialect='Draft2020-12 or missing declaration only; no rewriting',runtime_target='All included schemas have a validated reference; baseline generation remains enabled even if our compiler rejects',semantic_context='Original prompt/context preserved where available; authored witness prompts explicitly labeled',extractbench='No new original ExtractBench task added: local schema snapshots do not supply verified original document context; do not substitute invented context'),tasks=rows)
(OUT/'tasks.json').write_text(json.dumps(manifest,indent=2)+'\n')
(OUT/'exclusions.json').write_text(json.dumps(exclusions,indent=2)+'\n')
(OUT/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
load_manifest(OUT/'tasks.json')
summary=dict(tasks=len(rows),anchors=sum(t['selection_group']=='anchor15' for t in rows),by_benchmark=dict(collections.Counter(t['benchmark'] for t in rows)),by_group=dict(collections.Counter(t['selection_group'] for t in rows)),by_task_origin=dict(collections.Counter(t['task_origin'] for t in rows)),by_schema_origin=dict(collections.Counter(t['schema_origin'] for t in rows)),excluded=len(exclusions),exclusion_reasons=dict(collections.Counter(t['reason'] for t in exclusions)),aliases=sum(len(t['source_aliases']) for t in rows),valid_references=len(rows),probes=sum(len(t['probes']) for t in rows),manifest_sha256=hashlib.sha256((OUT/'tasks.json').read_bytes()).hexdigest())
(OUT/'inventory.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
