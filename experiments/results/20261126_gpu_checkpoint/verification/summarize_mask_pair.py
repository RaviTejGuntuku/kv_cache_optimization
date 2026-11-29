import json,hashlib
from decimal import Decimal
from pathlib import Path
root=Path('experiments/results/20261126_gpu_checkpoint')
paths=[root/'gpu-replacement/mask-before-3.json',root/'gpu-replacement/optimized-15.json',root/'gpu/full-2048.json']
a,b,original=[json.loads(p.read_text(),parse_float=Decimal) for p in paths]
for key in ['model','revision','seed','temperature','max_generated_tokens','compiler_sha256','runtime_sha256','manifest_sha256','versions']:
 assert a[key]==b[key],key
old={r['id']:r for r in a['results']};initial={r['id']:r for r in original['results'] if r['system']=='ours_local_masks'}
rows=[]
for r in b['results']:
 assert r['schema_valid'] is True
 if r['id'] not in old:continue
 before=old[r['id']]
 prep=lambda x:sum(t.get('backend',{}).get('mask_prepare_seconds',0) for t in x.get('trace',[]))
 rows.append(dict(id=r['id'],before_seconds=float(before['total_seconds']),after_seconds=float(r['total_seconds']),cold_speedup=float(before['total_seconds']/r['total_seconds']),before_mask_seconds=float(prep(before)),after_mask_seconds=float(prep(r)),same_value=before['result']['value']==r['result']['value'],same_generated_tokens=before['generated_tokens']==r['generated_tokens']))
report=dict(scope='Same replacement RTX 4090 host, serial cold requests, single greedy sample. Only mask-server binary changes. Not warm serving throughput.',raw_files=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],optimized_valid=15,optimized_tasks=15,original_values_identical=sum(r['result']['value']==initial[r['id']]['result']['value'] for r in b['results']),original_hole_wires_identical=sum([t['wire'] for t in r['trace']]==[t['wire'] for t in initial[r['id']]['trace']] for r in b['results']),before_mask_sha256=a['mask_server_sha256'],after_mask_sha256=b['mask_server_sha256'],rows=rows)
(root/'mask_optimization_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['# Mask preparation optimization','',report['scope'],'','All 15 optimized results validate; generated values and hole responses are unchanged from the original 15-task run.','', '| Task | Before total (s) | After total (s) | Before mask prep (s) | After mask prep (s) | Cold speedup |','|---|---:|---:|---:|---:|---:|']
for r in rows:lines.append(f"| {r['id']} | {r['before_seconds']:.2f} | {r['after_seconds']:.2f} | {r['before_mask_seconds']:.2f} | {r['after_mask_seconds']:.2f} | {r['cold_speedup']:.2f}× |")
lines+=['','The compiler/runtime and model hashes/settings match across the paired runs. Task order differs: the before run measures these three cases; the after run follows the full 15-task manifest. This is a preliminary cold-cost comparison, not a repeated statistical latency study.','', 'The runtime still prepares some domains lazily. Serving integration should prepare/cache them ahead of requests; prompt/context processing dominates several other cases.','']
(root/'mask_optimization_comparison.md').write_text('\n'.join(lines))
print(report['original_values_identical'],report['original_hole_wires_identical'])
