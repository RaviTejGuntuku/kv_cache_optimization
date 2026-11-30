"""Actual Qwen tokenizer linking and native reference reachability; CPU only."""
import argparse,hashlib,json,time
from pathlib import Path
from transformers import AutoTokenizer,AutoConfig
from implementation.prepared_schema import PreparedSchema
from implementation.runtime_session import RuntimeSession
from implementation.probe_generation import probe
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
parser=argparse.ArgumentParser(__doc__);parser.add_argument('--ids',nargs='*');parser.add_argument('--out',default='runtime_preflight.json');args=parser.parse_args()
MODEL='Qwen/Qwen3-8B';REVISION='b968826d9c46dd6066d109eabc6255188de91218'
tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
config=AutoConfig.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
vocabulary=ROOT/'experiments/results/20261129_original60_semantic_maps/vocabulary.json'
policy=dict(max_value_bytes=4096)
rows=[];report=dict(model=MODEL,revision=REVISION,vocabulary_sha256=hashlib.sha256(vocabulary.read_bytes()).hexdigest(),completion_policy=policy,mask_mode=2,measure_mass=True,scope='CPU preparation and native execution with scripted fixtures; not learned generation or empirical semantic accuracy.',results=rows)
for task in json.loads((HERE/'tasks.json').read_text())['tasks']:
 if args.ids and task['id'] not in args.ids:continue
 start=time.monotonic();row=dict(id=task['id'],schema_sha256=task['schema_sha256']);artifact=None
 try:
  artifact=PreparedSchema.prepare(task['schema'],vocabulary,tokenizer,config.vocab_size,completion_policy=policy,mask_mode=2,measure_mass=True)
  row.update(preparation='prepared',timings=artifact.timings)
  with RuntimeSession(artifact._runtime_artifact,semantic=True) as session:row['semantic_start']=session.receive()['status']
  with RuntimeSession(artifact._runtime_artifact,stream=True) as session:row['stream_start']=session.receive()['status']
 except Exception as e:row.update(preparation='error',error_type=type(e).__name__,error=str(e))
 finally:
  if artifact is not None:artifact.close()
 row['seconds']=time.monotonic()-start
 case=dict(id=task['id'],schema=task['schema'],task='',source='',max_output_bytes=32768,numeric_profile=dict(significant_digits=16,min_order=-12,max_order=12),generation_limits=dict(max_value_bytes=4096,max_items=16,max_properties=16,max_key_bytes=128,max_recursive_calls=128))
 try:row['reference_runtime']=probe(case,task['reference'])
 except Exception as e:row['reference_runtime']=dict(status='probe_error',error_type=type(e).__name__,error=str(e))
 examples=(task.get('enforcement_probe') or {}).get('admitted_invalid',[])
 if examples:
  example=examples[0];row['invalid_probe_identity']=dict(feature=example['feature'],instance_sha256=example['xgrammar_admission']['sha256'])
  try:row['invalid_runtime']=probe(case,example['instance'])
  except Exception as e:row['invalid_runtime']=dict(status='probe_error',error_type=type(e).__name__,error=str(e))
 rows.append(row);(HERE/args.out).write_text(json.dumps(report,indent=2)+'\n')
 print(len(rows),task['id'],row['preparation'],round(row['seconds'],2),row['reference_runtime'],row.get('invalid_runtime'),flush=True)
