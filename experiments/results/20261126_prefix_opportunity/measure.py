"""CPU-only adjacent-hole token prefix opportunity, without modifying context."""
import hashlib
import json
from pathlib import Path
from decimal import Decimal
from transformers import AutoTokenizer
from implementation.model_prompt import render_conformance,render_conformance_local

ROOT=Path('experiments/results/20261126_prefix_opportunity')
RAW=Path('experiments/results/20261126_gpu_checkpoint/gpu-replacement/optimized-15.json')
TOKENIZER=Path('implementation/build/tokenizers/qwen3-4b')
tokenizer=AutoTokenizer.from_pretrained(TOKENIZER,local_files_only=True)
raw=json.loads(RAW.read_text(),parse_float=Decimal)
def tokens(prompt):
    wire=tokenizer.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,
        add_generation_prompt=True,enable_thinking=False)
    return tokenizer.encode(wire,add_special_tokens=False)
def common_prefix(a,b):
    count=0
    for x,y in zip(a,b):
        if x!=y:break
        count+=1
    # Require at least one current input token to be evaluated. This is a
    # conservative accounting convention, not an engine implementation claim.
    return min(count,max(0,len(b)-1))
rows=[]
for task in raw['results']:
    row=dict(id=task['id'],holes=len(task['trace']),renderers={})
    for name,render in [('full',render_conformance),('local',render_conformance_local)]:
        previous=[];holes=[]
        for index,trace in enumerate(task['trace']):
            current=tokens(render(trace['packet']))
            reused=common_prefix(previous,current)
            holes.append(dict(index=index,target=trace['packet']['target'],input_tokens=len(current),
                reusable_prefix_tokens=reused,remaining_input_tokens=len(current)-reused))
            previous=current
        total=sum(h['input_tokens'] for h in holes)
        reuse=sum(h['reusable_prefix_tokens'] for h in holes)
        row['renderers'][name]=dict(total_input_tokens=total,reusable_prefix_tokens=reuse,
            remaining_input_tokens=total-reuse,reuse_fraction=reuse/total,holes=holes)
    rows.append(row)
report=dict(scope='Potential adjacent-hole prompt-prefix reuse only. No context deleted. No KV engine support, GPU latency, cache residency, or numerical-equivalence claim.',
    policy='Within each task, retain only the immediately preceding hole input-token sequence. Reset between tasks; first hole gets no reuse. Longest common token prefix is capped at current input length minus one. Previous generated answer tokens are not included.',
    raw_path=str(RAW),raw_sha256=hashlib.sha256(RAW.read_bytes()).hexdigest(),
    tokenizer_path=str(TOKENIZER),tokenizer_sha256=hashlib.sha256((TOKENIZER/'tokenizer.json').read_bytes()).hexdigest(),
    renderer_sha256=hashlib.sha256(Path('implementation/model_prompt.py').read_bytes()).hexdigest(),
    chat_template='single user message, add_generation_prompt=True, enable_thinking=False',
    rows=rows,totals={})
for name in ['full','local']:
    total=sum(r['renderers'][name]['total_input_tokens'] for r in rows)
    reuse=sum(r['renderers'][name]['reusable_prefix_tokens'] for r in rows)
    report['totals'][name]=dict(total_input_tokens=total,reusable_prefix_tokens=reuse,
        remaining_input_tokens=total-reuse,reuse_fraction=reuse/total)
ROOT.joinpath('prefix_counts.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['# Adjacent-hole prefix reuse opportunity','',report['scope'],'',report['policy'],'',
    'The full renderer preserves its entire original prompt. The local renderer is the separately labeled context-reduction ablation; this report does not attribute its prompt changes to prefix caching. Both are evaluated on frozen original-run decision packets, not new model trajectories.','',
    '| Task | Full input | Full reusable prefix | Full reuse | Local input | Local reusable prefix | Local reuse |',
    '|---|---:|---:|---:|---:|---:|---:|']
for row in rows:
    a=row['renderers']['full'];b=row['renderers']['local']
    lines.append(f"| {row['id']} | {a['total_input_tokens']:,} | {a['reusable_prefix_tokens']:,} | {a['reuse_fraction']:.1%} | {b['total_input_tokens']:,} | {b['reusable_prefix_tokens']:,} | {b['reuse_fraction']:.1%} |")
a=report['totals']['full'];b=report['totals']['local']
lines.extend([f"| **Total** | **{a['total_input_tokens']:,}** | **{a['reusable_prefix_tokens']:,}** | **{a['reuse_fraction']:.1%}** | **{b['total_input_tokens']:,}** | **{b['reusable_prefix_tokens']:,}** | **{b['reuse_fraction']:.1%}** |",'',
    f"Potential remaining input tokens: full {a['remaining_input_tokens']:,}; local {b['remaining_input_tokens']:,}. These counts are not latency predictions: attention still reads cached prefixes, cache handling has overhead, and compiled/schema work is unchanged.",'',
    'Actual reuse would require a backend that safely retains/truncates request-local model state for an identical token prefix, with compatible model parameters, positions and attention configuration. This analysis implements none of that and does not assume that the current decoder supports it. It evaluates a single previous input prefix, not an unlimited cache of all earlier requests.',''])
ROOT.joinpath('README.md').write_text('\n'.join(lines))
print(json.dumps(report['totals'],indent=2))
