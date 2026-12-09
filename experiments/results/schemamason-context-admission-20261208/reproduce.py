import json, tempfile, hashlib, time
from pathlib import Path
from transformers import AutoTokenizer
from implementation.context_admission import ByteChatTokenizer, ContextAdmissionError
from implementation.preserved_context_admission import PreservedPromptAdmission
from implementation.prepared_schema import PreparedSchema
from implementation.completion_certificate import policy_values
from implementation.prompt_template_bundle import load_template_bundle
from implementation.resident_experiment import instruction
ids=['B-kb_899_Normalized','B-kb_831_Normalized','T11','T19','B-kb_97_Normalized','B-kb_95_Normalized','B-kb_1028_Normalized','B-kb_47_Normalized']
import argparse
parser=argparse.ArgumentParser(description='CPU-only eight-case context admission regression')
parser.add_argument('--output',type=Path,required=True)
root=parser.parse_args().output;root.mkdir(parents=True,exist_ok=False)
model='mistralai/Mistral-7B-Instruct-v0.3';revision='c170c708c41dac9275d15a8fff4eca08d52bab71'
tokenizer=AutoTokenizer.from_pretrained(model,revision=revision,local_files_only=True)
bundle=load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json')
tasks=json.loads(Path('experiments/specs/revised_semantic60/tasks.json').read_text())['tasks']
policy=policy_values({'max_value_bytes':4096})
rows=[]
with tempfile.TemporaryDirectory() as td:
    vocab=Path(td)/'vocab.json';vocab.write_text(json.dumps(dict(vocabulary=[[i] for i in range(256)]+[[]],eos_id=256)))
    for task_id in ids:
        task=next(t for t in tasks if t['id']==task_id)
        print('PREPARE',task_id,flush=True);started=time.monotonic()
        with PreparedSchema.prepare(task['schema'],vocab,ByteChatTokenizer(),257,completion_policy=policy,measure_mass=False) as h:
            case=dict(h._prepared['case'],task=instruction(task),source='')
            try:c=PreservedPromptAdmission(h.artifact,h.manifest['semantic_index_capacity'],case,tokenizer,32768,model_id=model,schema_context='omit',template_bundle=bundle).certificate
            except ContextAdmissionError as e:c=e.certificate
            row=dict(task_id=task_id,certificate=c,generation_ran=False,seconds=time.monotonic()-started)
            rows.append(row)
            (root/(task_id+'.json')).write_text(json.dumps(row,indent=2)+'\n')
            print('RESULT',task_id,c['status'],c['required_context_tokens'],flush=True)
report=dict(scope='CPU admission regression; no GPU generation or output replacement',model=model,revision=revision,context_limit=32768,completion_policy=policy,prompt_sha256=bundle.sha256,rows=rows)
(root/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
