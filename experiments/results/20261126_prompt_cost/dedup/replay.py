import json
from decimal import Decimal
from pathlib import Path
from implementation.live_pilot import execute
from implementation.model_prompt import render_conformance_local,render_conformance
from implementation.run_semantic_tasks import exact_json
from transformers import AutoTokenizer
raw=json.loads(Path('experiments/results/20261126_warm_gpu/local-8192.json').read_text(),parse_float=Decimal)
row=next(r for r in raw['results'] if r['id']=='benchmark-stress-35')
manifest=json.loads(Path(raw['manifest']).read_text(),parse_float=Decimal)
task=next(t for t in manifest['tasks'] if t['id']==row['id'])
case=dict(id=task['id'],schema=task['schema'],task=task['input']['prompt_or_description'],source='',max_output_bytes=32768,numeric_profile=raw['numeric_profile'])
tok=AutoTokenizer.from_pretrained('implementation/build/tokenizers/qwen3-4b',local_files_only=True)
index=0
def provider(packet,decision):
 global index
 if index<len(row['trace']):
  t=row['trace'][index];index+=1
  assert packet['target']==t['packet']['target'],(packet['target'],t['packet']['target'])
  return dict(wire=t['wire'])
 Path('experiments/results/20261126_prompt_cost/dedup/failed_packet.json').write_text(exact_json(packet))
 print('NEXT',packet['target'],packet['breakpoint'])
 print('committed_entries',len(packet['committed']))
 for name,render in [('local',render_conformance_local),('full',render_conformance)]:
  prompt=render(packet);tokens=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=True,add_generation_prompt=True,enable_thinking=False)
  print(name,len(prompt),len(tokens))
 raise RuntimeError('REPLAY_COMPLETE')
print(execute(case,provider)['result'])
