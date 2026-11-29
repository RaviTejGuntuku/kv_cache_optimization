import json
from pathlib import Path
from experiments.analysis.headroom_replay_report import score_wire, failure_kind
from implementation.run_semantic_tasks import parse_json, exact_json
root=Path('experiments/results/20261127_headroom44_replay')
expected={('mistralai/Mistral-7B-Instruct-v0.3','benchmark-stress-10'),('mistralai/Mistral-Small-24B-Instruct-2501','benchmark-stress-10'),('mistralai/Mistral-Small-24B-Instruct-2501','benchmark-stress-26')}
original={}
for p in (root/'attempts').glob('*.json'):
 d=parse_json(p.read_text())
 if d['system']=='ours': original[d['model'],d['task_id']]=d
rows=[]
for p in sorted((root/'post-fix/attempts').glob('*.json')):
 d=parse_json(p.read_text()); key=d['model'],d['task_id']; assert key in expected
 assert d['system']=='ours' and d['phase']=='post_fix'
 old=original[key]; assert old['status']=='runtime_failure'
 for field in ['revision','seed','schema_sha256','manifest_sha256','frozen_snapshot_sha256','prompt','budgets','effective_generation_config']:
  assert d[field]==old[field],field
 for field in ['compiler','runtime']:
  assert d['binary_sha256'][field]==old['binary_sha256'][field],field
 assert d['binary_sha256']['mask_server']!=old['binary_sha256']['mask_server']
 assert d['attempt_id']!=old['attempt_id']
 score=score_wire(d['output'],d['effective_schema']) if d['status']=='success' else dict(outcome='incomplete' if d['status']=='incomplete' else 'error',failure_kind=failure_kind(d['status'],str(d.get('stop_reason'))))
 rows.append(dict(model=key[0],task=key[1],status=d['status'],outcome=score['outcome'],failure_kind=score['failure_kind'],reason=d.get('stop_reason'),seconds=d['timings']['T_request'],reasoning_tokens=d['reasoning_tokens'],final_tokens=d['final_tokens'],attempt_id=d['attempt_id'],original_attempt_id=old['attempt_id'],raw_file=str(p),binary_sha256=d['binary_sha256']))
assert len({(r['model'],r['task']) for r in rows})==len(rows)
report=dict(scope='Three explicitly authorized post-fix reruns; separate from 880 primary attempts',complete=len(rows)==3,expected=3,finished=len(rows),unchanged_configuration_verified=True,results=rows)
(root/'post-fix/verification.json').write_text(exact_json(report)+'\n')
lines=['# Three-case post-fix verification','','Original primary results remain unchanged. Same prompts, models, seeds, budgets, compiler and document runtime; patched mask-server only.','','| Model | Task | Outcome | Seconds | Answer tokens |','|---|---|---|---:|---:|']
for r in rows: lines.append(f"| {r['model']} | {r['task']} | {r['failure_kind']} | {float(r['seconds']):.1f} | {r['final_tokens']} |")
lines+=['',f"Completed: {len(rows)}/3. Successful outputs independently validated against the effective schema."]
(root/'post-fix/verification.md').write_text('\n'.join(lines)+'\n')
print(exact_json(report))
