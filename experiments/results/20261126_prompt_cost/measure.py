"""CPU-only prompt token-count ablation over frozen GPU decision packets."""
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from transformers import AutoTokenizer
from implementation.model_prompt import render_conformance,render_conformance_local

ROOT=Path('experiments/results/20261126_prompt_cost')
RAW=Path('experiments/results/20261126_gpu_checkpoint/gpu-replacement/optimized-15.json')
TOKENIZER=Path('implementation/build/tokenizers/qwen3-4b')
tokenizer=AutoTokenizer.from_pretrained(TOKENIZER,local_files_only=True)
raw=json.loads(RAW.read_text(),parse_float=Decimal)
def count(prompt):
    wire=tokenizer.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,
        add_generation_prompt=True,enable_thinking=False)
    return len(tokenizer.encode(wire,add_special_tokens=False))
rows=[]
for task in raw['results']:
    holes=[]
    for i,trace in enumerate(task['trace']):
        full=render_conformance(trace['packet']);local=render_conformance_local(trace['packet'])
        holes.append(dict(index=i,target=trace['packet']['target'],
            full_tokens=count(full),local_tokens=count(local),
            full_prompt_matches_saved=full==trace['prompt'],
            saved_input_tokens=trace['backend']['input_tokens']))
    full=sum(h['full_tokens'] for h in holes);local=sum(h['local_tokens'] for h in holes)
    rows.append(dict(id=task['id'],holes=len(holes),full_tokens=full,local_tokens=local,
        reduction_fraction=1-local/full,hole_details=holes))
report=dict(scope='CPU token counts only. Reuses old decision packets/choices; no new model outputs, semantic-quality measurements, validity measurements, or latency measurements.',
    raw_path=str(RAW),raw_sha256=hashlib.sha256(RAW.read_bytes()).hexdigest(),
    tokenizer_path=str(TOKENIZER),tokenizer_sha256=hashlib.sha256((TOKENIZER/'tokenizer.json').read_bytes()).hexdigest(),
    renderer_sha256=hashlib.sha256(Path('implementation/model_prompt.py').read_bytes()).hexdigest(),
    chat_template='single user message, add_generation_prompt=True, enable_thinking=False',
    full_tokens=sum(r['full_tokens'] for r in rows),local_tokens=sum(r['local_tokens'] for r in rows),rows=rows)
ROOT.joinpath('token_counts.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['# Local conformance prompt ablation: token counts','',report['scope'],'',
    'The optional `render_conformance_local` retains original task/source verbatim, all committed semantic values and decisions, local constraints, options, domain restrictions, generation limits, and description/title context. It omits the full document schema and verified internal selected-schema blobs. Existing full-context rendering is unchanged. Removing global schema context may change semantic choices; no equivalence or quality claim is made.','',
    '| Task | Holes | Full input tokens | Local input tokens | Reduction |','|---|---:|---:|---:|---:|']
for r in rows:lines.append(f"| {r['id']} | {r['holes']} | {r['full_tokens']:,} | {r['local_tokens']:,} | {r['reduction_fraction']:.1%} |")
lines+=['',f"Total: {report['full_tokens']:,} → {report['local_tokens']:,} input tokens across the same frozen holes.",'',
    'Counts include the same Qwen chat template used by the measured run. These are cumulative input tokens, not unique context tokens or output budgets. A fresh GPU run is needed to measure latency, validity, and semantic behavior. Local constraints can themselves contain rich subschemas; these remain in the prompt.', '']
ROOT.joinpath('README.md').write_text('\n'.join(lines))
print('Full/local',report['full_tokens'],report['local_tokens'])
print('Saved prompt matches',sum(h['full_prompt_matches_saved'] for r in rows for h in r['hole_details']))
print('Input token matches',all(h['full_tokens']==h['saved_input_tokens'] for r in rows for h in r['hole_details']))
