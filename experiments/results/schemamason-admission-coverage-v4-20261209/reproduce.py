import json,tempfile
from pathlib import Path
from transformers import AutoTokenizer,AutoConfig
from implementation.context_admission import ByteChatTokenizer,ContextAdmissionError
from implementation.preserved_context_admission import PreservedPromptAdmission
from implementation.prepared_schema import PreparedSchema
from implementation.completion_certificate import policy_values
from implementation.prompt_template_bundle import load_template_bundle
from implementation.resident_experiment import instruction
from implementation.prompt_model_catalog import PINS
models=['Qwen/Qwen3-8B','Qwen/Qwen3-14B','mistralai/Mistral-7B-Instruct-v0.3','mistralai/Mistral-Nemo-Instruct-2407']
profiles=[(m,AutoTokenizer.from_pretrained(m,revision=PINS[m],local_files_only=True),AutoConfig.from_pretrained(m,revision=PINS[m],local_files_only=True).max_position_embeddings) for m in models]
bundle=load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json')
tasks=json.loads(Path('experiments/specs/revised_semantic60/tasks.json').read_text())['tasks']
rows=[];out=Path('experiments/results/schemamason-admission-coverage-v4-20261209/coverage.json');out.parent.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as td:
 v=Path(td)/'v.json';v.write_text(json.dumps(dict(vocabulary=[[i] for i in range(256)]+[[]],eos_id=256)))
 for t in tasks:
  print('CHECK',t['id'],flush=True)
  try:
   with PreparedSchema.prepare(t['schema'],v,ByteChatTokenizer(),257,completion_policy=policy_values({'max_value_bytes':4096}),measure_mass=False) as h:
    case=dict(h._prepared['case'],task=instruction(t),source='')
    for m,tok,limit in profiles:
     try:c=PreservedPromptAdmission(h.artifact,h.manifest['semantic_index_capacity'],case,tok,limit,model_id=m,schema_context='omit',template_bundle=bundle).certificate
     except ContextAdmissionError as e:c=e.certificate
     rows.append(dict(task=t['id'],model=m,status=c['status'],required=c['required_context_tokens'],context_limit=limit,holes=c['maximum_holes']))
  except ValueError as e:
   rows.extend(dict(task=t['id'],model=m,status='compile_rejection',reason=str(e)) for m in models)
  out.write_text(json.dumps(dict(scope='CPU coverage audit using byte-reference compilation and pinned actual tokenizers; no GPU',rows=rows),indent=2)+'\n')
print('COMPLETE',len(rows),flush=True)
