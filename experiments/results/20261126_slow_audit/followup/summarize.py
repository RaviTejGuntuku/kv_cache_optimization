import json
from pathlib import Path
OUT=Path(__file__).parent
rows=[json.loads(line) for line in (OUT/'results.jsonl').read_text().splitlines()]
observations=[json.loads(line) for line in (OUT/'memory-observations.jsonl').read_text().splitlines()]
notes=json.loads((OUT/'manual_stops.json').read_text()) if (OUT/'manual_stops.json').exists() else {}
for selected in json.loads((OUT/'metadata.json').read_text())['selected']:
    if not any(row['id']==selected['id'] for row in rows):
        rows.append(dict(benchmark=selected['benchmark'],id=selected['id'],schema_sha256=selected['schema_sha256'],result=dict(status='deferred' if selected['id'] in notes else 'unstarted'),elapsed_seconds=None))
for row in rows:
    samples=[]
    for obs in observations:
        if obs['id']==row['id'] and obs['ps_elapsed_cpu_rss_kib']:
            samples.append(int(obs['ps_elapsed_cpu_rss_kib'].split()[-1]))
    row['max_observed_rss_kib']=max(samples) if samples else None
    if row['id'] in notes:row['manual_observation']=notes[row['id']]
(OUT/'summary.json').write_text(json.dumps(dict(scope='Five previously unstarted unchanged-source rechecks, sequential compiler execution. No automatic timeout. Observed RSS is sampled, not an exact process high-water mark.',rows=rows),indent=2)+'\n')
lines=['# Remaining slow-source rechecks','','Five unchanged sources, frozen compiler, same 8,192-byte document limit, numeric profile and 128 recursive-call allowance. No automatic timeout. Manual interruptions remain unresolved, never rejected.','', '| Source | Outcome | Seconds | Maximum observed RSS |','|---|---|---:|---:|']
for row in rows:
    rss='unobserved' if row['max_observed_rss_kib'] is None else f"{row['max_observed_rss_kib']/1024:.0f} MiB"
    seconds='—' if row['elapsed_seconds'] is None else f"{row['elapsed_seconds']:.2f}"
    status=row['result']['status']
    if row['result'].get('code'):status+=': '+row['result']['code']
    lines.append(f"| {row['id']} | {status} | {seconds} | {rss} |")
lines+=['','RSS is sampled every ten seconds; it may miss peaks or short-lived processes. Results establish compilation only, not runtime or semantic success. `metadata.json` records source and compiler identities. `results.jsonl` records outcomes; raw results are losslessly gzip-compressed in each case directory.','']
for name,note in notes.items():lines+=['- '+name+': '+note,'']
(OUT/'README.md').write_text('\n'.join(lines))
