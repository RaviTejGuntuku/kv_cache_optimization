"""Compare original local ablation with lossless committed-value deduplication."""
from decimal import Decimal
import hashlib,json,subprocess
from pathlib import Path
from transformers import AutoTokenizer
from implementation.model_prompt import render_conformance_local
ROOT=Path('experiments/results/20261126_prompt_cost/dedup')
packet=json.loads((ROOT/'failed_packet.json').read_text(),parse_float=Decimal)
old_source=subprocess.check_output(['git','show','2f0049ac:implementation/model_prompt.py'],text=True)
namespace={'__name__':'old_model_prompt'}
exec(compile(old_source,'old_model_prompt.py','exec'),namespace)
tokenizer_path=Path('implementation/build/tokenizers/qwen3-4b')
tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
results={}
for name,renderer in [('original_local',namespace['render_conformance_local']),('deduplicated_local',render_conformance_local)]:
    text=renderer(packet)
    ids=tokenizer.apply_chat_template([dict(role='user',content=text)],tokenize=True,
        add_generation_prompt=True,enable_thinking=False)
    results[name]=dict(characters=len(text),input_tokens=len(ids))
    (ROOT/(name+'.txt')).write_text(text)
report=dict(scope='CPU replay diagnosis and rendered token counts, not a rerun of model generation. Original failed GPU ablation retained unchanged.',
    raw_gpu_path='experiments/results/20261126_warm_gpu/local-8192.json',
    raw_gpu_sha256=hashlib.sha256(Path('experiments/results/20261126_warm_gpu/local-8192.json').read_bytes()).hexdigest(),
    failed_target=packet['target'],selected_array_count=packet['committed']['/parameters/pii/@count'],
    committed_entries=len(packet['committed']),internal_schema_entries=sum(k.endswith('/@schema') for k in packet['committed']),
    packet_sha256=hashlib.sha256((ROOT/'failed_packet.json').read_bytes()).hexdigest(),
    tokenizer_sha256=hashlib.sha256((tokenizer_path/'tokenizer.json').read_bytes()).hexdigest(),
    original_renderer_commit='2f0049ac',current_renderer_sha256=hashlib.sha256(Path('implementation/model_prompt.py').read_bytes()).hexdigest(),
    context_limit=32768,per_hole_output_reservation=1024,results=results)
(ROOT/'counts.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
